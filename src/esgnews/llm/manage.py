"""Install, start, stop and inspect the background LLM service (llama.cpp's llama-server)."""
import hashlib
import json
import os
import signal
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

from ..data.config import CFG as DATA_CFG
from ..data.download import fetch
from ..embed.manage import REGISTRY as EMBED_REGISTRY, WSL_LIBS, _alive
from ..paths import LLM, RUN
from .client import URL, health
from .config import CFG, MODEL, SERVER

REGISTRY = RUN / "llm.json"  # {"port", "pid"} of the running service
BIN = LLM / "bin"
MODELS = LLM / "models"
READY_TIMEOUT = 600  # seconds to wait for the model to load


def _fetch_json(url: str) -> object:
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path, size: int, sha256: str | None) -> None:
    """Segmented multi-connection, resumable download of one file (the data module's), verified against its SHA-256 when one is known."""
    if dest.exists() and dest.stat().st_size == size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    fetch(url, dest, size, int(DATA_CFG["download"]["conns"]))
    if sha256 and _sha256(dest) != sha256:
        dest.unlink()
        raise SystemExit(f"{dest.name}: SHA-256 mismatch; the file was removed, run the command again")


def _server_binary() -> Path | None:
    found = sorted((BIN / CFG["llama_cpp"]["tag"]).rglob("llama-server"))
    return found[0] if found else None


def _model_path() -> Path:
    return MODELS / MODEL["file"]


def install() -> None:
    """Download llama.cpp (CUDA build) and the GGUF model into data/llm/; finished downloads are skipped."""
    tag, build = CFG["llama_cpp"]["tag"], CFG["llama_cpp"]["build"]
    if _server_binary() is None:
        release = _fetch_json(f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}")
        names = [f"llama-{tag}-bin-ubuntu-{build}.tar.gz", f"cudart-llama-{tag}-bin-ubuntu-{build}.tar.gz"]
        assets = {a["name"]: a for a in release["assets"]}
        missing = [n for n in names if n not in assets]
        if missing:
            raise SystemExit(f"release {tag} has no asset {missing}; check [llama_cpp] in configs/llm.toml")
        print(f"[llm] llama.cpp {tag} ({build})")
        target = BIN / tag
        for n in names:
            a = assets[n]
            digest = a.get("digest", "")
            archive = LLM / "download" / n
            _download(a["browser_download_url"], archive, int(a["size"]), digest.removeprefix("sha256:") if digest.startswith("sha256:") else None)
            with tarfile.open(archive) as tf:
                tf.extractall(target, filter="data")
            archive.unlink()
        if _server_binary() is None:
            raise SystemExit(f"no llama-server found in {target}")
    m = MODEL
    if not _model_path().exists():
        tree = _fetch_json(f"https://huggingface.co/api/models/{m['repo']}/tree/main")
        entry = next((e for e in tree if e["path"] == m["file"]), None)
        if entry is None:
            raise SystemExit(f"{m['repo']} has no file {m['file']}; check [model] in configs/llm.toml")
        print(f"[llm] {m['repo']}/{m['file']}")
        _download(f"https://huggingface.co/{m['repo']}/resolve/main/{m['file']}", _model_path(), int(entry["size"]), (entry.get("lfs") or {}).get("oid"))
    print(f"[llm] installed: {_server_binary()}, {_model_path()}")


def _load() -> dict | None:
    return json.loads(REGISTRY.read_text()) if REGISTRY.exists() else None


def _command(binary: Path) -> list[str]:
    sv, m = SERVER, MODEL
    cmd = [str(binary), "-m", str(_model_path()), "--alias", m["alias"], "--host", sv["host"], "--port", str(sv["port"]),
           "-c", str(sv["context"]), "--parallel", str(sv["parallel"]), "-ngl", "99", "-t", str(sv["threads"]),
           "-b", str(sv["batch"]), "-ub", str(sv["ubatch"]), "-fa", "on", "--cache-type-k", sv["cache_type"], "--cache-type-v", sv["cache_type"],
           "--jinja", *m.get("extra_args", [])]
    return cmd


def start() -> None:
    """Start the service in the background and wait until the model is loaded."""
    binary = _server_binary()
    if binary is None or not _model_path().exists():
        raise SystemExit("llama.cpp or the model is missing; run: uv run esgnews llm install")
    cur = _load()
    if cur and _alive(cur["pid"]):
        raise SystemExit("the service is already running; stop it first: uv run esgnews llm stop")
    emb = json.loads(EMBED_REGISTRY.read_text()) if EMBED_REGISTRY.exists() else None
    if emb and _alive(emb["pid"]):
        raise SystemExit("the embedding service is running and holds GPU memory; stop it first: uv run esgnews embed stop")
    libs = sorted({str(p.parent) for p in (BIN / CFG["llama_cpp"]["tag"]).rglob("*.so*")})
    old = os.environ.get("LD_LIBRARY_PATH")
    env = {**os.environ, "LD_LIBRARY_PATH": ":".join([*libs, WSL_LIBS, *([old] if old else [])])}
    RUN.mkdir(parents=True, exist_ok=True)
    port = int(SERVER["port"])
    log = RUN / f"llm-{port}.log"
    p = subprocess.Popen(_command(binary), stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    REGISTRY.write_text(json.dumps({"port": port, "pid": p.pid}))  # written at once, so stop works after an interruption
    print(f"loading {MODEL['alias']} on port {port} ...", end="", flush=True)
    t0 = time.time()
    while not health():
        if p.poll() is not None or time.time() - t0 > READY_TIMEOUT:
            raise SystemExit(f"\nthe service failed to become ready; see {log}")
        time.sleep(2)
    print(f" ready in {time.time() - t0:.0f}s")


def stop() -> None:
    cur = _load()
    if cur and _alive(cur["pid"]):
        os.killpg(cur["pid"], signal.SIGTERM)
        print(f"stopped pid {cur['pid']} (port {cur['port']})")
    else:
        print("the service is not running")
    REGISTRY.unlink(missing_ok=True)


def status() -> None:
    cur = _load()
    if not cur:
        print("the service is not registered")
        return
    alive = _alive(cur["pid"])
    state = "ready" if alive and health() else ("loading" if alive else "dead")
    print(f"port {cur['port']}  pid {cur['pid']}  {state}  log: data/run/llm-{cur['port']}.log  {URL}")

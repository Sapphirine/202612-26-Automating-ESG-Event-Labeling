"""Start, stop and inspect the background embedding service."""
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from ..paths import ROOT, RUN
from .client import health
from .config import CFG


REGISTRY = RUN / "embed.json"  # {"port", "pid"} of the running service
WSL_LIBS = "/usr/lib/wsl/lib"  # WSL GPU driver libraries


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _load() -> dict | None:
    return json.loads(REGISTRY.read_text()) if REGISTRY.exists() else None


def _launch_env() -> tuple[list[str], dict]:
    """Command prefix and environment for running inside envs/embed-service/ (Keras + TensorFlow, CUDA 12 pip wheels).

    The pip-installed CUDA libraries (nvidia/*/lib) are not on the system library path; TF would silently fall back to the
    CPU, so they go on LD_LIBRARY_PATH before the process starts (together with the WSL driver libraries).
    """
    uv = ["uv", "run", "--project", str(ROOT / "envs" / "embed-service"), "--no-sync"]
    try:
        site = subprocess.run([*uv, "python", "-c", "import site; print(site.getsitepackages()[0])"],
                              check=True, capture_output=True, text=True).stdout.strip()
    except subprocess.CalledProcessError:
        raise SystemExit("the embed environment is missing; create it with: uv sync --project envs/embed-service")
    libs = [str(p) for p in sorted(Path(site).glob("nvidia/*/lib"))]
    old = os.environ.get("LD_LIBRARY_PATH")
    env = {**os.environ, "LD_LIBRARY_PATH": ":".join([*libs, WSL_LIBS, *([old] if old else [])])}
    nvcc = Path(site) / "nvidia" / "cuda_nvcc"  # XLA looks for nvvm/libdevice here
    if nvcc.is_dir():
        env["XLA_FLAGS"] = " ".join(filter(None, [os.environ.get("XLA_FLAGS"), f"--xla_gpu_cuda_data_dir={nvcc}"]))
    return uv, env


READY_TIMEOUT = 900  # seconds to wait for the model to load and warm up


def start() -> None:
    """Start the service in the background and wait until it is ready."""
    cur = _load()
    if cur and _alive(cur["pid"]):
        raise SystemExit("the service is already running; stop it first: uv run esgnews embed stop")
    uv, env = _launch_env()
    RUN.mkdir(parents=True, exist_ok=True)
    port = int(CFG["service"]["port"])
    log = RUN / f"embed-{port}.log"
    p = subprocess.Popen([*uv, "python", "-m", "esgnews.embed.server", "--port", str(port)],
                         stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    REGISTRY.write_text(json.dumps({"port": port, "pid": p.pid}))  # written at once, so stop works after an interruption
    print(f"loading on port {port} ...", end="", flush=True)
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
    h = health() if alive else None
    state = "ready" if h else ("loading" if alive else "dead")
    print(f"port {cur['port']}  pid {cur['pid']}  {state}  log: data/run/embed-{cur['port']}.log" + (f"  {h['model']} dim {h['dim']}" if h else ""))

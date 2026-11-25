"""Segmented multi-connection download: a large file is cut into chunks fetched concurrently by several threads with HTTP Range; resumable.

Progress is kept in <file>.state (indices of finished chunks), data is written to <file>.part, and renamed once everything is complete.
After that the SHA-256 is checked against the registry; a <file>.verified marker records a successful check.
"""

import hashlib
import http.client
import json
import os
import threading
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .config import CFG
from .progress import Bar
from .registry import Source

DL = CFG["download"]
HEADERS = {"User-Agent": "esgnews/0.1"}
CHUNK = DL["chunk_mb"] << 20
BLOCK = DL["block_mb"] << 20


class _Stopped(Exception):
    pass


def probe(url: str) -> int:
    """Return the file's total size in bytes; the server must support Range."""
    req = urllib.request.Request(url, headers={**HEADERS, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        if r.status != 206:
            raise OSError("server does not support Range requests")
        return int(r.headers["Content-Range"].rsplit("/", 1)[1])


def get_range(url: str, start: int, end: int, sink: Callable[[int, bytes], None], stop: threading.Event | None = None) -> None:
    """Download bytes [start, end] and hand each block to sink(offset, data); on error, retry from the position already received."""
    pos = start
    for attempt in range(DL["retries"]):
        try:
            req = urllib.request.Request(url, headers={**HEADERS, "Range": f"bytes={pos}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:  # if the server returned the whole file with 200, the offsets written would be wrong
                    raise OSError(f"Range request returned {r.status}")
                while b := r.read(BLOCK):
                    if stop is not None and stop.is_set():
                        raise _Stopped
                    sink(pos, b)
                    pos += len(b)
            if pos != end + 1:  # read(amt) just returns empty when the connection drops midway and raises nothing, so only the length reveals it
                raise OSError("incomplete data")
            return
        except (OSError, http.client.HTTPException):
            if attempt == DL["retries"] - 1:
                raise
            time.sleep(2**attempt)


def fetch(url: str, dest: Path, size: int, conns: int) -> None:
    remote = probe(url)
    if remote != size:
        raise SystemExit(f"size mismatch for {dest.name}: registry says {size}, server says {remote}")
    if dest.exists() and dest.stat().st_size == size:
        print(f"  already complete: {dest.name}")
        return

    part = dest.with_name(dest.name + ".part")
    state = dest.with_name(dest.name + ".state")
    done: set[int] = set()
    if state.exists() and part.exists():
        s = json.loads(state.read_text())
        if s["size"] == size and s["chunk"] == CHUNK:
            done = set(s["done"])

    def save() -> None:
        tmp = state.with_suffix(".tmp")
        tmp.write_text(json.dumps({"size": size, "chunk": CHUNK, "done": sorted(done)}))
        tmp.replace(state)

    fd = os.open(part, os.O_RDWR | os.O_CREAT)
    os.ftruncate(fd, size)
    got = sum(min(CHUNK, size - i * CHUNK) for i in done)
    lock = threading.Lock()
    stop = threading.Event()
    bar = Bar(dest.name, size, got)

    def sink(pos: int, b: bytes) -> None:
        nonlocal got
        os.pwrite(fd, b, pos)
        with lock:
            got += len(b)
            bar.update(got)

    todo = [i for i in range(-(-size // CHUNK)) if i not in done]
    try:
        with ThreadPoolExecutor(conns) as pool:
            futs = {pool.submit(get_range, url, i * CHUNK, min((i + 1) * CHUNK, size) - 1, sink, stop): i for i in todo}
            try:
                for f in as_completed(futs):
                    f.result()
                    done.add(futs[f])
                    save()
            except BaseException:
                stop.set()  # make running download threads exit promptly so Ctrl+C does not wait for a whole chunk
                for f in futs:
                    f.cancel()
                bar.abort()
                raise
    finally:
        os.close(fd)
    bar.update(size, final=True)
    part.replace(dest)
    state.unlink(missing_ok=True)


def verify(dest: Path, sha256: str) -> None:
    """Check the SHA-256 once; a <file>.verified marker skips the check next time. A wrong file is deleted, so a re-run downloads it again."""
    marker = dest.with_name(dest.name + ".verified")
    if marker.exists():
        return
    h = hashlib.sha256()
    size = dest.stat().st_size
    bar = Bar("sha256", size)
    with dest.open("rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
            bar.update(f.tell())
    bar.update(size, final=True)
    if h.hexdigest() != sha256:
        dest.unlink()
        raise SystemExit(f"checksum mismatch for {dest.name}: deleted, run the command again")
    marker.write_text(sha256 + "\n")


def download(src: Source, conns: int) -> None:
    src.raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{src.name}] {src.filename}")
    try:
        fetch(src.url, src.path, src.size, conns)
        verify(src.path, src.sha256)
    except (OSError, http.client.HTTPException) as e:
        raise SystemExit(f"[{src.name}] failed: {e} (re-run the same command to resume)")

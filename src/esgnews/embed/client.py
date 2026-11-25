"""Client for the running embedding service."""
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .config import CFG

URL = f"http://{CFG['service']['host']}:{CFG['service']['port']}"


def health() -> dict | None:
    """Model info if the service is up and ready, else None."""
    try:
        with urllib.request.urlopen(URL, timeout=2) as r:
            return json.load(r)
    except OSError:
        return None


def _post(texts: list[str]) -> np.ndarray:
    req = urllib.request.Request(URL, json.dumps({"texts": texts}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        n, d = map(int, r.headers["X-Shape"].split(","))
        return np.frombuffer(r.read(), np.float16).reshape(n, d)


def encode(texts: list[str]) -> np.ndarray:
    """L2-normalized float16 embeddings in input order. Two requests are in flight, so the service never waits for the next one."""
    if health() is None:
        raise SystemExit("the embedding service is not ready; start it with: uv run esgnews embed serve, check with: uv run esgnews embed status")
    step = int(CFG["service"]["chunk"])
    chunks = [texts[i:i + step] for i in range(0, len(texts), step)]
    with ThreadPoolExecutor(2) as ex:
        parts = list(ex.map(_post, chunks))
    return np.concatenate(parts) if parts else np.zeros((0, 0), np.float16)

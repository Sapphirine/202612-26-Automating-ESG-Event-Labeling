"""The embedding service: POST {"texts": [...]} -> raw float16 bytes (header X-Shape: n,dim); GET -> model info."""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .config import CFG
from .model import M, Embedder


def serve(port: int) -> None:
    emb = Embedder()
    print(f"model loaded: GPU memory {emb.gpu_mib()} MiB", flush=True)
    # Warm up before listening: every XLA compilation and the memory peak happen here, so the service counts as ready only
    # with its full memory footprint, and a model that does not fit fails here, at startup.
    emb.warmup()
    print(f"warm-up done: GPU memory {emb.gpu_mib()} MiB", flush=True)
    lock = threading.Lock()  # one forward pass at a time

    class H(BaseHTTPRequestHandler):
        def _send(self, body: bytes, ctype: str, headers: dict | None = None) -> None:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            info = {"model": M["repo"], "dim": emb.dim, "max_length": M["max_length"], "dtype": M["dtype"]}
            self._send(json.dumps(info).encode(), "application/json")

        def do_POST(self) -> None:
            texts = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["texts"]
            with lock:
                v = emb.encode(texts)
            self._send(v.tobytes(), "application/octet-stream", {"X-Shape": f"{v.shape[0]},{v.shape[1]}"})

        def log_message(self, *args) -> None:
            pass

    print(f"serving {M['repo']} (dim {emb.dim}) on port {port}", flush=True)
    ThreadingHTTPServer((CFG["service"]["host"], port), H).serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    serve(p.parse_args().port)

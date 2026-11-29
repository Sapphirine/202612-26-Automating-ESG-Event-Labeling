"""Measure the throughput of the running LLM service on real articles of the sample (data/samples/sample.parquet).

Every article is sent with the same labeling instruction as a system message, and the model answers with a short JSON object, which is the
shape of the real labeling work. Three runs are timed over the same articles: one request at a time with the prompt cache on, the same with it off
(so the gain from the shared instruction prefix shows), and as many requests at once as the service has slots with the cache on.
The numbers come from the service's own timings: tokens read per second (prompt processing) and written per second (generation).
"""

import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq

from ..paths import SAMPLES
from . import client
from .config import SERVER

SYSTEM = ("You label financial news for ESG events. Read the article and answer with one JSON object and nothing else, with the keys "
          '"category" (one of "environmental", "social", "governance", "none"), "company_is_subject" (true or false) and "reason" (at most 20 words).')


def _chats(n: int, chars: int) -> list[list[dict]]:
    if not (SAMPLES / "sample.parquet").exists():
        raise SystemExit("data/samples/sample.parquet not found; run: uv run esgnews data sample")
    t = pq.read_table(SAMPLES / "sample.parquet", columns=["title", "body"])
    step = max(t.num_rows // n, 1)
    rows = [t.slice(i, 1).to_pylist()[0] for i in range(0, t.num_rows, step)][:n]
    return [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"{r['title']}\n\n{r['body'][:chars]}"}] for r in rows]


def _run(chats: list[list[dict]], workers: int, cache: bool, max_tokens: int) -> dict:
    lat: list[float] = []

    def one(m: list[dict]) -> dict:
        t = time.time()
        r = client.chat_raw(m, max_tokens=max_tokens, temperature=0.0, cache_prompt=cache)
        lat.append(time.time() - t)
        return r

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, chats))
    wall = time.time() - t0
    tm = [r.get("timings", {}) for r in res]
    return {"wall": wall, "per_s": len(chats) / wall, "prompt": sum(r["usage"]["prompt_tokens"] for r in res), "cached": sum(x.get("cache_n", 0) for x in tm),
            "gen": sum(r["usage"]["completion_tokens"] for r in res), "read_tps": statistics.mean(x.get("prompt_per_second", 0) for x in tm),
            "write_tps": statistics.mean(x.get("predicted_per_second", 0) for x in tm), "p50": statistics.median(lat), "p95": sorted(lat)[int(0.95 * (len(lat) - 1))]}


def bench(n: int, chars: int, max_tokens: int) -> None:
    if not client.health():
        raise SystemExit("the LLM service is not ready; start it with: uv run esgnews llm serve")
    chats = _chats(n, chars)
    slots = int(SERVER["parallel"])
    print(f"[bench] {len(chats)} articles of at most {chars} characters, answers of at most {max_tokens} tokens; warming up")
    client.chat_raw(chats[0], max_tokens=max_tokens, temperature=0.0)
    print(f"{'run':<28}{'articles/s':>11}{'wall s':>8}{'read tok/s':>11}{'write tok/s':>12}{'cached/prompt tok':>19}{'p50 s':>7}{'p95 s':>7}")
    for label, workers, cache in ((f"1 at a time, cache on", 1, True), ("1 at a time, cache off", 1, False), (f"{slots} at once, cache on", slots, True)):
        r = _run(chats, workers, cache, max_tokens)
        print(f"{label:<28}{r['per_s']:>11.2f}{r['wall']:>8.1f}{r['read_tps']:>11.0f}{r['write_tps']:>12.1f}{r['cached']:>10}/{r['prompt']:<8}{r['p50']:>7.1f}{r['p95']:>7.1f}")
    print(f"[bench] at the last rate, 1,000 articles take {1000 / r['per_s'] / 60:.0f} minutes")

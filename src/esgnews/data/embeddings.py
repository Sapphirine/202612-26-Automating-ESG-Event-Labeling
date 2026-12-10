"""Embed the distinct article bodies of data/news/ with the embedding service, once over the whole corpus.

  data/embeddings/bodies.parquet     body_id, body: every distinct body, sorted by body_id; one row group is one shard
  data/embeddings/emb-NNNNN.parquet  body_id, emb: float16, L2-normalized, one file per shard
  data/embeddings/meta.json          model, dimension, max_length and dtype the embeddings were made with

body_id is the first 16 hex characters of the MD5 of the body, so the same text under several tickers has one embedding.
The embedding service must be running (uv run esgnews embed serve). Finished shards are skipped on a re-run.
"""

import json
import shutil
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..embed import client
from ..paths import EMBEDDINGS, NEWS, sample_file
from .config import CFG
from .db import connect, run

BODIES = EMBEDDINGS / "bodies.parquet"
META = EMBEDDINGS / "meta.json"


def _progress(label: str, done: int, total: int, t0: float, final: bool = False) -> None:
    el = time.time() - t0
    left = int(el / done * (total - done)) if done else None
    eta = "--" if left is None else f"{left // 3600}h{left % 3600 // 60:02d}m"
    line = f"  {label} {done}/{total}  elapsed {int(el) // 60}m{int(el) % 60:02d}s  ETA {eta}"
    tty = sys.stdout.isatty()
    print("\r" + line + "\033[K" if tty else line, end="\n" if final or not tty else "", flush=True)


def _bodies() -> None:
    """Write the distinct bodies, sorted by body_id, in row groups of embeddings.shard_rows."""
    ST = CFG.stage
    con = connect()
    tmp = BODIES.with_name(BODIES.name + ".tmp")
    run(con, f"""COPY (SELECT substr(md5(body), 1, 16) AS body_id, any_value(body) AS body
                  FROM read_parquet('{NEWS}/*/*.parquet') GROUP BY 1 ORDER BY 1)
                  TO '{tmp}' (FORMAT parquet, COMPRESSION {ST.compression}, ROW_GROUP_SIZE {CFG.embeddings.shard_rows})""",
         "distinct bodies")
    tmp.replace(BODIES)


def embed(redo: bool) -> None:
    if not NEWS.exists():
        raise SystemExit(f"{NEWS} not found; run: uv run esgnews data stage fnspid_news")
    info = client.health()
    if not info:
        raise SystemExit("the embedding service is not ready; start it with: uv run esgnews embed serve")
    meta = {k: info[k] for k in ("model", "dim", "max_length", "dtype")}
    if redo:
        shutil.rmtree(EMBEDDINGS, ignore_errors=True)
    if META.exists() and json.loads(META.read_text()) != meta:
        raise SystemExit(f"{EMBEDDINGS} was made with other settings ({META.read_text()}); use --redo to rebuild it")
    EMBEDDINGS.mkdir(parents=True, exist_ok=True)
    if not BODIES.exists():
        print("[embeddings] collecting the distinct bodies")
        _bodies()
    META.write_text(json.dumps(meta, indent=1))

    pf = pq.ParquetFile(BODIES)
    n_shards = pf.num_row_groups
    todo = [k for k in range(n_shards) if not (EMBEDDINGS / f"emb-{k:05d}.parquet").exists()]
    print(f"[embeddings] {meta['model']} (max_length {meta['max_length']}): {n_shards - len(todo)}/{n_shards} shards done, {len(todo)} to do")
    cap = int(meta["max_length"]) * 8  # characters sent per text: well beyond the token limit, only to keep requests small
    t0 = time.time()
    for n, k in enumerate(todo):
        t = pf.read_row_group(k)
        v = client.encode([b[:cap] for b in t["body"].to_pylist()])
        arr = pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1), type=pa.float16()), int(meta["dim"]))
        tmp = EMBEDDINGS / f"emb-{k:05d}.parquet.tmp"
        pq.write_table(pa.table({"body_id": t["body_id"], "emb": arr}), tmp, compression=CFG.stage.compression)
        tmp.replace(EMBEDDINGS / f"emb-{k:05d}.parquet")
        _progress("shards", n + 1, len(todo), t0, final=n + 1 == len(todo))
    print(f"[embeddings] {n_shards} shards in {EMBEDDINGS}")


def load_embeddings() -> tuple[np.ndarray, np.ndarray]:
    """All embeddings as one float16 matrix, and the matching sorted body_ids."""
    files = sorted(EMBEDDINGS.glob("emb-*.parquet"))
    n = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    dim = int(json.loads(META.read_text())["dim"])
    ids, emb, at = np.empty(n, dtype="U16"), np.empty((n, dim), dtype=np.float16), 0
    for f in files:
        t = pq.read_table(f)
        m = t.num_rows
        ids[at:at + m] = t["body_id"].to_numpy(zero_copy_only=False)
        emb[at:at + m] = t["emb"].combine_chunks().values.to_numpy().reshape(m, dim)
        at += m
    if not np.all(ids[1:] > ids[:-1]):
        raise SystemExit("data/embeddings is not sorted by body_id; rebuild it with: uv run esgnews data embed --redo")
    return ids, emb


def of_set(source: str, body_id: np.ndarray) -> np.ndarray:
    """The embeddings of the given bodies of a data set, one row each: for the sample they are read from data/embeddings, for another data set (the Alpaca sample) they are made now by the embedding service."""
    if source == "sample":
        ids, emb = load_embeddings()
        return emb[np.searchsorted(ids, body_id)]
    info = client.health()
    if not info:
        raise SystemExit("the embedding service is not ready; start it with: uv run esgnews embed serve")
    t = pq.read_table(sample_file(source), columns=["body_id", "body"]).to_pydict()
    text = dict(zip(t["body_id"], t["body"], strict=True))
    cap = int(info["max_length"]) * 8  # characters sent per text, as in embed()
    return client.encode([text[b][:cap] for b in body_id])


def normalize(rows: np.ndarray) -> np.ndarray:
    """A float32 copy of the rows, each scaled to unit length."""
    x = rows.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)

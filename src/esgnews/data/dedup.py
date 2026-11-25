"""Dedup stage, run once over the whole corpus; every step reads the previous step's output from data/dedup/ and writes its own.

  embed   distinct article bodies (data/dedup/bodies.parquet) -> embeddings by the embedding service (data/dedup/embeddings/),
          resumable shard by shard
  edges   per ticker, every pair of distinct bodies whose cosine similarity is at least dedup.edge_floor (data/dedup/edges.parquet),
          computed once so that the threshold can be swept afterwards without recomputing

The embedding service must be running for `embed` (uv run esgnews embed serve). Output is built in a .tmp name and renamed at the end.
"""

import json
import shutil
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..embed import client
from ..paths import DEDUP, NEWS, TMP
from .config import CFG
from .stage import _run

DD = CFG["dedup"]
BODIES = DEDUP / "bodies.parquet"  # distinct bodies (body_id, body), sorted by body_id; one row group is one embedding shard
EMB = DEDUP / "embeddings"  # emb-00000.parquet ...: body_id, emb (float16, L2-normalized), plus meta.json
ARTICLES = DEDUP / "articles.parquet"  # article_id, ticker, body_id, date, n_chars: the link from articles to bodies
EDGES = DEDUP / "edges.parquet"  # ticker, body_a, body_b, cos


def _con() -> duckdb.DuckDBPyConnection:
    ST = CFG["stage"]
    TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config={"threads": str(ST["threads"]), "memory_limit": ST["memory_limit"], "temp_directory": str(TMP)})
    con.execute("SET enable_progress_bar = true")
    con.execute("SET enable_progress_bar_print = false")
    return con


def _need(path: Path, what: str, cmd: str) -> None:
    if not path.exists():
        raise SystemExit(f"{path} not found; {what}: {cmd}")


def _progress(label: str, done: int, total: int, t0: float, final: bool = False) -> None:
    el = time.time() - t0
    left = int(el / done * (total - done)) if done else None
    eta = "--" if left is None else f"{left // 3600}h{left % 3600 // 60:02d}m"
    line = f"  {label} {done}/{total}  elapsed {int(el) // 60}m{int(el) % 60:02d}s  ETA {eta}"
    tty = sys.stdout.isatty()
    print("\r" + line + "\033[K" if tty else line, end="\n" if final or not tty else "", flush=True)


def embed(redo: bool) -> None:
    _need(NEWS, "run the stage first", "uv run esgnews data stage fnspid_news")
    info = client.health()
    if not info:
        raise SystemExit("the embedding service is not ready; start it with: uv run esgnews embed serve")
    meta = {k: info[k] for k in ("model", "dim", "max_length", "dtype")}
    if redo:
        shutil.rmtree(EMB, ignore_errors=True)
    meta_file = EMB / "meta.json"
    if meta_file.exists() and json.loads(meta_file.read_text()) != meta:
        raise SystemExit(f"{EMB} was made with other settings ({meta_file.read_text()}); use --redo to rebuild it")
    EMB.mkdir(parents=True, exist_ok=True)

    if not BODIES.exists():
        print("[dedup] collecting the distinct bodies")
        con = _con()
        tmp = BODIES.with_name(BODIES.name + ".tmp")
        _run(con, f"""COPY (SELECT substr(md5(body), 1, 16) AS body_id, any_value(body) AS body
                      FROM read_parquet('{NEWS}/*/*.parquet') GROUP BY 1 ORDER BY 1)
                      TO '{tmp}' (FORMAT parquet, COMPRESSION {CFG['stage']['compression']}, ROW_GROUP_SIZE {int(DD['shard_rows'])})""",
             "distinct bodies")
        tmp.replace(BODIES)
    meta_file.write_text(json.dumps(meta, indent=1))

    pf = pq.ParquetFile(BODIES)
    n_shards = pf.num_row_groups
    todo = [k for k in range(n_shards) if not (EMB / f"emb-{k:05d}.parquet").exists()]
    print(f"[dedup] embedding with {meta['model']} (max_length {meta['max_length']}): {n_shards - len(todo)}/{n_shards} shards done, "
          f"{len(todo)} to do")
    cap = int(meta["max_length"]) * 8  # characters sent per text: well beyond the token limit, only to keep requests small
    t0 = time.time()
    for n, k in enumerate(todo):
        t = pf.read_row_group(k)
        texts = [b[:cap] for b in t["body"].to_pylist()]
        v = client.encode(texts)
        arr = pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1), type=pa.float16()), int(meta["dim"]))
        tmp = EMB / f"emb-{k:05d}.parquet.tmp"
        pq.write_table(pa.table({"body_id": t["body_id"], "emb": arr}), tmp, compression=CFG["stage"]["compression"])
        tmp.replace(EMB / f"emb-{k:05d}.parquet")
        _progress("embed shards", n + 1, len(todo), t0, final=n + 1 == len(todo))
    print(f"[dedup] embeddings done: {n_shards} shards in {EMB}")


def _articles(con: duckdb.DuckDBPyConnection) -> None:
    tmp = ARTICLES.with_name(ARTICLES.name + ".tmp")
    _run(con, f"""COPY (SELECT article_id, ticker, substr(md5(body), 1, 16) AS body_id, date, length(body) AS n_chars
                  FROM read_parquet('{NEWS}/*/*.parquet')) TO '{tmp}' (FORMAT parquet, COMPRESSION {CFG['stage']['compression']})""",
         "article index")
    tmp.replace(ARTICLES)


def edges(redo: bool) -> None:
    _need(EMB / "meta.json", "embed first", "uv run esgnews data dedup embed")
    if EDGES.exists() and not redo:
        print(f"{EDGES} already exists; use --redo to rebuild it")
        return
    n_shards = pq.ParquetFile(BODIES).num_row_groups
    missing = [k for k in range(n_shards) if not (EMB / f"emb-{k:05d}.parquet").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {n_shards} embedding shards are missing; finish: uv run esgnews data dedup embed")
    con = _con()
    if redo or not ARTICLES.exists():
        _articles(con)

    print("[dedup] loading the embeddings")
    ids, mats = [], []
    for k in range(n_shards):
        t = pq.read_table(EMB / f"emb-{k:05d}.parquet")
        ids += t["body_id"].to_pylist()
        mats.append(t["emb"].combine_chunks().values.to_numpy(zero_copy_only=False).reshape(len(t), -1))
    emb = np.concatenate(mats)
    del mats
    row = {b: i for i, b in enumerate(ids)}
    print(f"  {len(ids):,} bodies, dimension {emb.shape[1]}, {emb.nbytes / 1e9:.1f} GB in memory")

    floor, block = float(DD["edge_floor"]), int(DD["block"])
    bins = np.round(np.arange(floor, 1.0001, 0.01), 4)
    count_edges = np.append(bins[:-1], 2.0)  # the last bin takes everything above it (float rounding can give cos slightly over 1)
    hist = np.zeros(len(bins) - 1, np.int64)
    pairs = con.sql(f"SELECT ticker, list(DISTINCT body_id) FROM read_parquet('{ARTICLES}') GROUP BY ticker ORDER BY ticker").fetchall()
    tmp = EDGES.with_name(EDGES.name + ".tmp")
    schema = pa.schema([("ticker", pa.string()), ("body_a", pa.string()), ("body_b", pa.string()), ("cos", pa.float32())])
    w = pq.ParquetWriter(tmp, schema, compression=CFG["stage"]["compression"])
    buf: list[pa.Table] = []
    buffered = n_edges = 0
    t0 = time.time()
    for n, (ticker, bodies) in enumerate(pairs):
        e = emb[[row[b] for b in bodies]].astype(np.float32)
        b = np.array(bodies)
        cols = np.arange(len(b))[None, :]
        for s in range(0, len(b), block):
            sim = e[s:s + block] @ e.T
            ii, jj = np.nonzero((sim >= floor) & (cols > np.arange(s, s + len(sim))[:, None]))  # each pair once: column after row
            if len(ii):
                c = sim[ii, jj]
                buf.append(pa.table({"ticker": pa.array([ticker] * len(ii)), "body_a": b[ii + s], "body_b": b[jj], "cos": c}, schema))
                hist += np.histogram(c, count_edges)[0]
                buffered += len(ii)
                n_edges += len(ii)
        if buffered >= 2_000_000:
            w.write_table(pa.concat_tables(buf))
            buf, buffered = [], 0
        if n % 200 == 0 or n + 1 == len(pairs):
            _progress("tickers", n + 1, len(pairs), t0, final=n + 1 == len(pairs))
    if buf:
        w.write_table(pa.concat_tables(buf))
    w.close()
    tmp.replace(EDGES)
    report = {"edge_floor": floor, "tickers": len(pairs), "bodies": len(ids), "edges": n_edges, "seconds": round(time.time() - t0),
              "edges_by_cosine": {f"{bins[i]:.2f}-{bins[i + 1]:.2f}": int(hist[i]) for i in range(len(hist))}}
    (DEDUP / "edges.report.json").write_text(json.dumps(report, indent=1))
    print(f"[dedup] {n_edges:,} edges with cosine >= {floor} in {EDGES}; histogram in {DEDUP / 'edges.report.json'}")

"""Draw the sample of articles to label, once, from data/news/ and data/embeddings/.

  data/samples/sample.parquet       article_id, body_id, ticker, date, year, title, url, body, part, cluster, order
  data/samples/sample.report.json   parameters, pool size, how the sample is spread over years, tickers and parts, what was rejected

The unit is the distinct body: a story tagged with several tickers is drawn at most once, under one randomly chosen ticker.
The sample has two parts:

  random    stratified by year (quota of a year proportional to its row count ** year_exponent), then random. Unbiased within a year;
            validation and test are cut from this part only.
  coverage  the corpus embeddings are clustered (spherical k-means), and articles are taken round-robin over the clusters, so that
            rare topics are not drowned by the bulk of ordinary news. Training data only.

In both parts an article is rejected when its ticker already has ticker_cap * size articles, or when its cosine similarity
to an article drawn earlier reaches dup_cos; so a story republished or rewritten almost word for word enters at most once. Recurring templates whose
members differ in content are not limited by this and keep their share of the corpus.
`order` ranks the articles within a part so that any prefix of a part keeps its design (the year proportions of the random part, the even spread
over clusters of the coverage part); label in that order and stop whenever the budget ends. No keyword or company-name signal is used anywhere.
"""

import json
import math
import time

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..paths import EMBEDDINGS, NEWS, SAMPLES, TMP
from .config import CFG
from .embeddings import META
from .stage import _run

SM, ST = CFG["sample"], CFG["stage"]
SAMPLE = SAMPLES / "sample.parquet"


def _load_embeddings() -> tuple[np.ndarray, np.ndarray]:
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


def _pool(con: duckdb.DuckDBPyConnection, seed: int) -> pa.Table:
    """One row per distinct body (under a random one of its tickers) with a long enough body."""
    return con.execute(f"""
        SELECT article_id, substr(md5(body), 1, 16) AS body_id, ticker, year(date) AS year
        FROM read_parquet('{NEWS}/*/*.parquet', hive_partitioning = true)
        WHERE length(body) >= {int(SM['min_body_chars'])}
        QUALIFY row_number() OVER (PARTITION BY body_id ORDER BY hash(article_id || '{seed}')) = 1""").to_arrow_table()


def _year_quotas(avail: dict, total: int, exponent: float) -> dict:
    """Split total over the years with weights count ** exponent; a year never gets more than it has, the rest goes to the others."""
    quota, free, left = {}, dict(avail), total
    while free and left > 0:
        w = {y: n ** exponent for y, n in free.items()}
        share = {y: left * w[y] / sum(w.values()) for y in free}
        full = [y for y in free if share[y] >= free[y]]
        if not full:
            base = {y: int(share[y]) for y in free}
            extra = sorted(free, key=lambda y: share[y] - base[y], reverse=True)[:left - sum(base.values())]
            for y in free:
                quota[y] = base[y] + (y in extra)
            return quota
        for y in full:
            quota[y] = free.pop(y)
            left -= quota[y]
    return {**quota, **{y: 0 for y in free}}


def _normalize(rows: np.ndarray) -> np.ndarray:
    x = rows.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _kmeans(x: np.ndarray, k: int, iters: int, rng: np.random.Generator) -> np.ndarray:
    c = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        a = (x @ c.T).argmax(1)
        for j in range(k):
            m = a == j
            c[j] = x[m].mean(0) if m.any() else x[rng.integers(len(x))]
        c /= np.linalg.norm(c, axis=1, keepdims=True)
    return c


def _assign(emb: np.ndarray, rows: np.ndarray, centers: np.ndarray, step: int = 16384) -> np.ndarray:
    out = np.empty(len(rows), dtype=np.int32)
    for s in range(0, len(rows), step):
        out[s:s + step] = (_normalize(emb[rows[s:s + step]]) @ centers.T).argmax(1)
    return out


class _Drawer:
    """Accepts articles from a candidate order under the quota, ticker and similarity rules; remembers the embeddings it accepted."""

    def __init__(self, emb: np.ndarray, capacity: int, tcap: int, dup: float):
        self.emb, self.tcap, self.dup = emb, tcap, dup
        self.ref = np.empty((capacity, emb.shape[1]), dtype=np.float32)
        self.n = 0
        self.ticker_n: dict = {}
        self.rejected = {"ticker_cap": 0, "similar": 0}

    def draw(self, order: np.ndarray, emb_row: np.ndarray, key: np.ndarray, quota: dict, ticker: np.ndarray, chunk: int = 4096) -> list:
        left, got = dict(quota), []
        for s in range(0, len(order), chunk):
            if not any(left.values()):
                break
            cand = []
            for i in order[s:s + chunk]:
                if left.get(key[i], 0) <= 0:
                    continue
                if self.ticker_n.get(ticker[i], 0) >= self.tcap:
                    self.rejected["ticker_cap"] += 1
                    continue
                cand.append(i)
            if not cand:
                continue
            x = _normalize(self.emb[emb_row[cand]])
            near = (x @ self.ref[:self.n].T).max(1) >= self.dup if self.n else np.zeros(len(cand), dtype=bool)
            within = x @ x.T
            taken: list = []
            for p, i in enumerate(cand):
                if near[p] or (taken and within[p, taken].max() >= self.dup):
                    self.rejected["similar"] += 1
                elif left[key[i]] > 0 and self.ticker_n.get(ticker[i], 0) < self.tcap:
                    taken.append(p)
                    left[key[i]] -= 1
                    self.ticker_n[ticker[i]] = self.ticker_n.get(ticker[i], 0) + 1
                    got.append(i)
            if taken:
                self.ref[self.n:self.n + len(taken)] = x[taken]
                self.n += len(taken)
        return got


def sample(size: int | None, random_share: float | None, redo: bool) -> None:
    if not NEWS.exists() or not (EMBEDDINGS / "meta.json").exists():
        raise SystemExit("data/news or data/embeddings not found; run: uv run esgnews data stage fnspid_news, then: uv run esgnews data embed")
    SAMPLES.mkdir(parents=True, exist_ok=True)
    if SAMPLE.exists() and not redo:
        raise SystemExit(f"{SAMPLE} exists; use --redo to draw it again")
    size = int(size or SM["size"])
    share = float(SM["random_share"] if random_share is None else random_share)
    n_random = round(size * share)
    tcap = max(1, math.ceil(float(SM["ticker_cap"]) * size))
    seed = int(SM["seed"])
    rng = np.random.default_rng(seed)
    t0 = time.time()

    print(f"[sample] {size} articles ({n_random} random, {size - n_random} coverage), at most {tcap} per ticker, similarity limit {SM['dup_cos']}")
    print("[sample] loading embeddings")
    ids, emb = _load_embeddings()

    print("[sample] collecting the candidate bodies")
    TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config={"threads": str(ST["threads"]), "memory_limit": ST["memory_limit"], "temp_directory": str(TMP)})
    con.execute("SET enable_progress_bar = true")
    con.execute("SET enable_progress_bar_print = false")
    pool = _pool(con, seed)
    body_id = pool["body_id"].to_numpy(zero_copy_only=False).astype("U16")
    article_id = pool["article_id"].to_numpy(zero_copy_only=False)
    ticker = pool["ticker"].to_numpy(zero_copy_only=False)
    year = pool["year"].to_numpy()
    emb_row = np.searchsorted(ids, body_id)
    if not np.all(ids[np.minimum(emb_row, len(ids) - 1)] == body_id):
        raise SystemExit("some bodies of data/news have no embedding; run: uv run esgnews data embed")
    n = len(body_id)
    print(f"[sample] {n} candidate bodies  {int(time.time() - t0)}s")

    drawer = _Drawer(emb, size, tcap, float(SM["dup_cos"]))
    years, counts = np.unique(year, return_counts=True)
    quota = _year_quotas(dict(zip(years.tolist(), counts.tolist())), n_random, float(SM["year_exponent"]))
    picked_random = drawer.draw(rng.permutation(n), emb_row, year, quota, ticker)
    print(f"[sample] random part: {len(picked_random)}/{n_random}  {int(time.time() - t0)}s")

    k = int(SM["clusters"])
    fit = rng.choice(n, min(int(SM["cluster_fit_rows"]), n), replace=False)
    centers = _kmeans(_normalize(emb[emb_row[fit]]), k, int(SM["cluster_iters"]), rng)
    cluster = _assign(emb, emb_row, centers)
    print(f"[sample] {k} clusters fitted and assigned  {int(time.time() - t0)}s")

    free = np.ones(n, dtype=bool)
    free[picked_random] = False
    perm = rng.permutation(np.flatnonzero(free))
    by_cluster = np.argsort(cluster[perm], kind="stable")
    first = np.searchsorted(cluster[perm][by_cluster], np.arange(k))
    rank = np.empty(len(perm), dtype=np.int64)
    rank[by_cluster] = np.arange(len(perm)) - first[cluster[perm][by_cluster]]
    order = perm[np.argsort(rank, kind="stable")]
    picked_cov = drawer.draw(order, emb_row, np.zeros(n, dtype=np.int8), {0: size - n_random}, ticker)
    print(f"[sample] coverage part: {len(picked_cov)}/{size - n_random}  {int(time.time() - t0)}s")

    seen: dict = {}
    spread = []
    for i in picked_random:
        seen[year[i]] = seen.get(year[i], 0) + 1
        spread.append((seen[year[i]] - 0.5) / quota[year[i]])
    rank_random = np.argsort(np.argsort(spread, kind="stable"), kind="stable")
    pick = np.array(picked_random + picked_cov, dtype=np.int64)
    sel = pa.table({"article_id": article_id[pick], "part": ["random"] * len(picked_random) + ["coverage"] * len(picked_cov), "cluster": cluster[pick],
                    "order": np.concatenate([rank_random, np.arange(len(picked_cov))]).astype(np.int32)},
                   schema=pa.schema([("article_id", pa.string()), ("part", pa.string()), ("cluster", pa.int32()), ("order", pa.int32())]))
    con.register("sel", sel)
    out = SAMPLE
    tmp = out.with_name(out.name + ".tmp")
    _run(con, f"""COPY (SELECT n.article_id, substr(md5(n.body), 1, 16) AS body_id, n.ticker, n.date, year(n.date) AS year, n.title, n.url, n.body,
                  s.part, s.cluster, s."order"
                  FROM read_parquet('{NEWS}/*/*.parquet', hive_partitioning = true) n JOIN sel s USING (article_id) ORDER BY n.article_id)
                  TO '{tmp}' (FORMAT parquet, COMPRESSION {ST['compression']})""", "sample rows")
    tmp.replace(out)

    pool_years = dict(zip(years.tolist(), counts.tolist()))
    report = {
        "size": size, "drawn": len(pick), "random_share": share, "ticker_cap_articles": tcap, "candidate_bodies": n,
        "params": {k_: SM[k_] for k_ in ("min_body_chars", "year_exponent", "ticker_cap", "dup_cos", "clusters", "cluster_fit_rows", "cluster_iters", "seed")},
        "drawn_per_part": {"random": len(picked_random), "coverage": len(picked_cov)},
        "rejected": drawer.rejected,
        "random_part_per_year": {str(y): {"pool": pool_years[y], "quota": quota[y], "drawn": int((year[picked_random] == y).sum())} for y in sorted(pool_years)},
        "coverage_part_clusters_used": int(len(np.unique(cluster[picked_cov]))) if picked_cov else 0,
        "tickers": int(len(np.unique(ticker[pick]))),
        "top_tickers": sorted(((t, int((ticker[pick] == t).sum())) for t in np.unique(ticker[pick])), key=lambda x: -x[1])[:10],
    }
    (SAMPLES / "sample.report.json").write_text(json.dumps(report, indent=1))
    print(f"[sample] {len(pick)} articles in {out}  ({int(time.time() - t0)}s); report: {SAMPLES / 'sample.report.json'}")

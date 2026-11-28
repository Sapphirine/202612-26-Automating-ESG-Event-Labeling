"""Split the sample into train, validation and test, keeping near-duplicates together.

  data/samples/split.parquet       article_id, body_id, group, group_size, split
  data/samples/split.report.json   sizes per split, part and year, group sizes, the audit

Articles whose embeddings have cosine similarity of at least group_cos are joined into one group (union-find, so the relation is transitive),
and a group goes to one split as a whole. Only a group made entirely of articles of the random part, and of at most max_group articles, can go
to validation or test; every other group is training data. Eligible groups are placed year by year along the `order` column, always into the split
that is furthest below its target share, so any prefix of the labeling order keeps the proportions.

The audit recomputes, independently of the groups, the highest cosine similarity between every two different splits and stops with an error
(writing nothing) if one reaches group_cos. It also reports how close each validation and test article is to the training articles.
An existing split is kept unless --redo is given: once labels exist, a different split would mix labeled articles between the splits.
"""

import json
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..paths import SAMPLES
from .config import CFG
from .sample import SAMPLE, _load_embeddings, _normalize

SP = CFG["split"]
SPLIT = SAMPLES / "split.parquet"
REPORT = SAMPLES / "split.report.json"
NAMES = ("train", "val", "test")
STEP = 4096  # rows of the similarity matrix computed at a time


def _groups(x: np.ndarray, thr: float) -> np.ndarray:
    """Group id (0..k-1, in order of the first member) of every row; rows are joined when their cosine similarity reaches thr."""
    parent = np.arange(len(x))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for s in range(0, len(x), STEP):
        r, c = np.nonzero(x[s:s + STEP] @ x.T >= thr)
        r = r + s
        for i, j in zip(r[c > r].tolist(), c[c > r].tolist()):
            a, b = find(i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return np.unique([find(i) for i in range(len(x))], return_inverse=True)[1]


def _assign(group: np.ndarray, part: np.ndarray, year: np.ndarray, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split code (0 train, 1 val, 2 test) of every row, and which groups were eligible for validation or test."""
    k = int(group.max()) + 1
    size = np.bincount(group, minlength=k)
    touches_coverage = np.bincount(group, weights=(part == "coverage"), minlength=k) > 0
    eligible = ~touches_coverage & (size <= int(SP["max_group"]))
    by_order = np.lexsort((order, group))
    first = by_order[np.searchsorted(group[by_order], np.arange(k))]  # earliest member of each group in labeling order
    target = np.array([1 - float(SP["val_share"]) - float(SP["test_share"]), float(SP["val_share"]), float(SP["test_share"])])
    code = np.zeros(k, dtype=np.int8)
    gyear = year[first]
    for y in np.unique(gyear[eligible]):
        gs = np.flatnonzero(eligible & (gyear == y))
        placed = np.zeros(3)
        for g in gs[np.argsort(order[first[gs]], kind="stable")]:
            c = int(np.argmax(target * (placed.sum() + size[g]) - placed))
            code[g] = c
            placed[c] += size[g]
    return code[group], eligible


def _nearest(x: np.ndarray, split: np.ndarray) -> np.ndarray:
    """For every row, the highest cosine similarity to a row of each split (a row is not compared with itself)."""
    out = np.full((len(x), 3), -1.0, dtype=np.float32)
    for s in range(0, len(x), STEP):
        sim = x[s:s + STEP] @ x.T
        sim[np.arange(len(sim)), np.arange(s, s + len(sim))] = -1
        for c in range(3):
            if (split == c).any():
                out[s:s + STEP, c] = sim[:, split == c].max(1)
    return out


def split(redo: bool) -> None:
    if not SAMPLE.exists():
        raise SystemExit(f"{SAMPLE} not found; run: uv run esgnews data sample")
    if SPLIT.exists() and not redo:
        raise SystemExit(f"{SPLIT} exists; use --redo to make it again")
    t0 = time.time()
    t = pq.read_table(SAMPLE, columns=["article_id", "body_id", "part", "year", "order"])
    article_id, body_id = t["article_id"].to_numpy(zero_copy_only=False), t["body_id"].to_numpy(zero_copy_only=False).astype("U16")
    part, year, order = t["part"].to_numpy(zero_copy_only=False), t["year"].to_numpy(), t["order"].to_numpy()
    print(f"[split] {len(body_id)} articles; loading embeddings")
    ids, emb = _load_embeddings()
    x = _normalize(emb[np.searchsorted(ids, body_id)])
    del emb

    thr = float(SP["group_cos"])
    group = _groups(x, thr)
    code, eligible = _assign(group, part, year, order)
    size = np.bincount(group)
    print(f"[split] {len(size)} groups, largest {size.max()}  {int(time.time() - t0)}s")

    near = _nearest(x, code)
    cross = {f"{NAMES[a]}-{NAMES[b]}": float(near[code == a, b].max()) for a in range(3) for b in range(a + 1, 3) if (code == a).any() and (code == b).any()}
    bad = {k: v for k, v in cross.items() if v >= thr}
    if bad:
        raise SystemExit(f"audit failed: articles of different splits have similarity of at least {thr}: {bad}")

    pq.write_table(pa.table({"article_id": article_id, "body_id": body_id, "group": group.astype(np.int32), "group_size": size[group].astype(np.int32),
                             "split": np.array(NAMES)[code]}), SPLIT.with_name(SPLIT.name + ".tmp"), compression=CFG["stage"]["compression"])
    SPLIT.with_name(SPLIT.name + ".tmp").replace(SPLIT)

    eval_rows = code > 0
    report = {
        "articles": len(code), "groups": len(size),
        "params": {k: SP[k] for k in ("val_share", "test_share", "group_cos", "max_group")},
        "sizes": {n: int((code == c).sum()) for c, n in enumerate(NAMES)},
        "by_part": {n: {p: int(((code == c) & (part == p)).sum()) for p in ("random", "coverage")} for c, n in enumerate(NAMES)},
        "by_year": {n: {str(y): int(((code == c) & (year == y)).sum()) for y in np.unique(year)} for c, n in enumerate(NAMES)},
        "group_sizes": {"1": int((size == 1).sum()), "2": int((size == 2).sum()), "3-5": int(((size >= 3) & (size <= 5)).sum()),
                        "6-20": int(((size >= 6) & (size <= 20)).sum()), ">20": int((size > 20).sum()), "largest": int(size.max())},
        "random_articles_forced_to_train": int(((part == "random") & ~eligible[group]).sum()),
        "audit_max_similarity_between_splits": cross,
        "val_test_to_train_nearest": {q: float(np.quantile(near[eval_rows, 0], p)) for q, p in (("median", 0.5), ("p90", 0.9), ("p99", 0.99), ("max", 1.0))} if eval_rows.any() else {},
    }
    REPORT.write_text(json.dumps(report, indent=1))
    print(f"[split] train {report['sizes']['train']}, val {report['sizes']['val']}, test {report['sizes']['test']}; "
          f"highest similarity between splits {max(cross.values()):.4f} (limit {thr})  {int(time.time() - t0)}s")
    print(f"[split] {SPLIT}; report: {REPORT}")

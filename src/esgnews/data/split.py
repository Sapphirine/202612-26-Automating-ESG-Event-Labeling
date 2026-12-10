"""Split the articles of the sample that have a gate label into train, validation and test, keeping near-duplicates together and both gate answers in all three.

  data/samples/<set>.split.parquet       article_id, body_id, group, group_size, split, part
  data/samples/<set>.split.report.json   sizes per split, part and year, the articles per gate answer and split, group sizes, the audit

<set> is the sample or the Alpaca sample (--source). The embeddings of the sample are those of data/embeddings; those of the Alpaca sample are made at the start of the split by the embedding service.

It runs after labeling, on the articles of the set labeled successfully in the gate run data/labels/<name>.jsonl, and takes the gate answer (esg true or false) of each of them as
its stratum. Articles whose embeddings have cosine similarity of at least group_cos are joined into
one group (union-find, so the relation is transitive), and a group goes to one split as a whole; a group of more than max_group articles is training
data. The groups are placed one at a time, those with the rarest stratum first, each into the split whose share of the strata in the group is furthest
below its target, so both answers are spread over the three splits in the shares val_share, test_share and the rest.

The audit recomputes, independently of the groups, the highest cosine similarity between every two different splits and stops with an error
(writing nothing) if one reaches group_cos. It also reports how close each validation and test article is to the training articles.
An existing split is kept unless --redo is given: the split is made once, when labeling is done and before the final student is trained.
"""

import json
import time

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..paths import LABELS, sample_file, split_file
from .config import CFG
from .embeddings import normalize, of_set

SP = CFG.split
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


def _assign(group: np.ndarray, stratum: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Split code (0 train, 1 val, 2 test) of every row; the groups are placed rarest stratum first, each where its strata are furthest below target."""
    k = int(group.max()) + 1
    kinds = np.unique(stratum)
    count = np.zeros((k, len(kinds)))
    np.add.at(count, (group, np.searchsorted(kinds, stratum)), 1)
    total = count.sum(0)
    share = np.array([1 - SP.val_share - SP.test_share, SP.val_share, SP.test_share])
    placed = np.zeros((3, len(kinds)))
    code = np.zeros(k, dtype=np.int8)
    big = count.sum(1) > SP.max_group
    placed[0] += count[big].sum(0)
    rarest = np.where(count > 0, total, np.inf).min(1)  # the size of the rarest stratum in each group
    for g in np.lexsort((rng.permutation(k), rarest)):
        if not big[g]:
            c = int(np.argmax(((share[:, None] * total - placed) * count[g] / total).sum(1)))
            code[g] = c
            placed[c] += count[g]
    return code[group]


def _labeled(path) -> dict[str, str]:
    """The gate answer ("esg" or "none") of every article with a successful label in the file, the latest label if there are several."""
    from ..label.store import latest

    rows = duckdb.sql(f"SELECT article_id, CASE WHEN esg THEN 'esg' ELSE 'none' END FROM {latest(path)} WHERE error IS NULL").fetchall()
    return dict(rows)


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


def split(name: str | None, redo: bool, source: str) -> None:
    from ..label.batch import run_name

    name = run_name(name, source, "gate")
    labels = LABELS / f"{name}.jsonl"
    sample, out = sample_file(source), split_file(source)
    report_file = out.with_name(f"{source}.split.report.json")
    if not sample.exists():
        raise SystemExit(f"{sample} not found; run: uv run esgnews data {'sample' if source == 'sample' else source}")
    if not labels.exists():
        raise SystemExit(f"{labels} not found; label first: uv run esgnews label batch submit --task gate --source {source} --n N, then fetch")
    if out.exists() and not redo:
        raise SystemExit(f"{out} exists; use --redo to make it again")
    t0 = time.time()
    stratum_of = _labeled(labels)
    t = pq.read_table(sample, columns=["article_id", "body_id", "part", "year", "order"])
    keep = np.isin(t["article_id"].to_numpy(zero_copy_only=False), list(stratum_of))
    if not keep.any():
        raise SystemExit(f"no article of the {source} data set has a successful label in {labels.name}")
    t = t.filter(keep)
    article_id, body_id = t["article_id"].to_numpy(zero_copy_only=False), t["body_id"].to_numpy(zero_copy_only=False).astype("U16")
    part, year = t["part"].to_numpy(zero_copy_only=False), t["year"].to_numpy()
    stratum = np.array([stratum_of[a] for a in article_id])
    print(f"[split] {len(body_id)} labeled articles of {labels.name}, {int((stratum == 'esg').sum())} with ESG information; loading embeddings")
    x = normalize(of_set(source, body_id))

    thr = SP.group_cos
    group = _groups(x, thr)
    code = _assign(group, stratum, np.random.default_rng(SP.seed))
    size = np.bincount(group)
    print(f"[split] {len(size)} groups, largest {size.max()}  {int(time.time() - t0)}s")

    near = _nearest(x, code)
    cross = {f"{NAMES[a]}-{NAMES[b]}": float(near[code == a, b].max()) for a in range(3) for b in range(a + 1, 3) if (code == a).any() and (code == b).any()}
    bad = {k: v for k, v in cross.items() if v >= thr}
    if bad:
        raise SystemExit(f"audit failed: articles of different splits have similarity of at least {thr}: {bad}")

    pq.write_table(pa.table({"article_id": article_id, "body_id": body_id, "group": group.astype(np.int32), "group_size": size[group].astype(np.int32),
                             "split": np.array(NAMES)[code], "part": part}), out.with_name(out.name + ".tmp"), compression=CFG.stage.compression)
    out.with_name(out.name + ".tmp").replace(out)

    eval_rows = code > 0
    by_stratum = {s: {n: int(((code == c) & (stratum == s)).sum()) for c, n in enumerate(NAMES)} for s in np.unique(stratum)}
    report = {
        "labels": name, "articles": len(code), "groups": len(size),
        "params": SP.model_dump(),
        "sizes": {n: int((code == c).sum()) for c, n in enumerate(NAMES)},
        "by_part": {n: {p: int(((code == c) & (part == p)).sum()) for p in np.unique(part)} for c, n in enumerate(NAMES)},
        "by_year": {n: {str(y): int(((code == c) & (year == y)).sum()) for y in np.unique(year)} for c, n in enumerate(NAMES)},
        "by_gate_answer": by_stratum,
        "group_sizes": {"1": int((size == 1).sum()), "2": int((size == 2).sum()), "3-5": int(((size >= 3) & (size <= 5)).sum()),
                        "6-20": int(((size >= 6) & (size <= 20)).sum()), ">20": int((size > 20).sum()), "largest": int(size.max())},
        "audit_max_similarity_between_splits": cross,
        "val_test_to_train_nearest": {q: float(np.quantile(near[eval_rows, 0], p)) for q, p in (("median", 0.5), ("p90", 0.9), ("p99", 0.99), ("max", 1.0))} if eval_rows.any() else {},
    }
    report_file.write_text(json.dumps(report, indent=1))
    print(f"[split] train {report['sizes']['train']}, val {report['sizes']['val']}, test {report['sizes']['test']}; "
          f"highest similarity between splits {max(cross.values()):.4f} (limit {thr})  {int(time.time() - t0)}s")
    print(f"[split] {out}; report: {report_file}")

"""What the student learns from and is checked on: the articles of the sample with their gate answers, by split, and the gold sets as text alone."""
import json
from typing import NamedTuple

import duckdb
import numpy as np

from ..label.batch import run_name
from ..label.store import latest
from ..paths import GOLD, LABELS, MODELS, sample_file, split_file

SPLITS = ("train", "val", "test")  # the splits of data/samples/<set>.split.parquet


class Examples(NamedTuple):
    article_id: list[str]  # in order of article_id
    text: list[str]  # what the student reads
    y: np.ndarray  # 1 where the article carries ESG information (the gate answer of the teacher, or `relevant` of ESG-FTSE), else 0; -1 when the set has no such label


def text(title: str | None, body: str) -> str:
    """The student reads the title and the text, without the date. A gold set has no title (ESG-FTSE joins it to the text, ML-ESG has paragraphs), so it is read as its text alone."""
    return f"{title}\n\n{body}" if title else body


def _flag(source: str) -> str:
    """The option that names a data set in the command an error message suggests; none for the sample, which is the default."""
    return "" if source == "sample" else f" --source {source}"


def trained_on(name: str) -> str:
    """The data set (the sample or the Alpaca sample) the run `name` was trained on."""
    return json.loads((MODELS / name / "fit.json").read_text())["data"]


def sample_examples(split: str, limit: int | None = None, source: str = "sample") -> Examples:
    """The articles of a split of a data set (the sample or the Alpaca sample) that have a successful gate label; with `limit`, only the first that many (a trial run)."""
    if split not in SPLITS:
        raise SystemExit(f"unknown split {split}; choose from: {', '.join(SPLITS)}")
    gate, sample, parts = LABELS / f"{run_name(None, source, 'gate')}.jsonl", sample_file(source), split_file(source)
    for f in (gate, sample, parts):
        if not f.exists():
            raise SystemExit(f"{f} not found; label with --task gate{_flag(source)}, then run: uv run esgnews data split{_flag(source)}")
    rows = duckdb.sql(f"""
        SELECT s.article_id, p.title, p.body, g.esg FROM read_parquet('{parts}') s
        JOIN read_parquet('{sample}') p USING (article_id)
        JOIN (SELECT * FROM {latest(gate)} WHERE error IS NULL) g USING (article_id)
        WHERE s.split = '{split}' ORDER BY s.article_id {f'LIMIT {limit}' if limit else ''}""").fetchall()
    return Examples([r[0] for r in rows], [text(r[1], r[2]) for r in rows], np.array([int(r[3]) for r in rows], dtype=np.int8))


def gold_examples(source: str) -> Examples:
    """The articles of a gold set; `y` is `relevant` for esgftse and -1 for a set without a binary label."""
    f = GOLD / f"{source}.parquet"
    if not f.exists():
        raise SystemExit(f"{f} not found; run: uv run esgnews data download {source}, then data gold {source}")
    has = "relevant" in [c[0] for c in duckdb.sql(f"DESCRIBE SELECT * FROM read_parquet('{f}')").fetchall()]
    rows = duckdb.sql(f"SELECT article_id, title, body, {'relevant' if has else 'NULL'} FROM read_parquet('{f}') ORDER BY article_id").fetchall()
    return Examples([r[0] for r in rows], [text(r[1], r[2]) for r in rows], np.array([int(r[3]) if has else -1 for r in rows], dtype=np.int8))


def events(source: str = "sample") -> set[str]:
    """The articles the teacher's detailed labels report an ESG event for (the first key issue is not "none"). Only the labeled part of the data set has them."""
    f = LABELS / f"{run_name(None, source, 'detail')}.jsonl"
    if not f.exists():
        raise SystemExit(f"{f} not found; label first: uv run esgnews label batch submit --n N{_flag(source)}, then fetch")
    rows = duckdb.sql(f"SELECT article_id FROM {latest(f)} WHERE error IS NULL AND issues[1] != 'none'").fetchall()
    return {r[0] for r in rows}

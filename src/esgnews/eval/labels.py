"""The teacher's answers as the evaluation reads them: one row per article, the latest line of the run's file in data/labels/, and what the run cost."""
from typing import NamedTuple

import duckdb

from ..label.batch import run_name
from ..label.config import BATCH, GEMINI
from ..label.store import latest
from ..paths import LABELS


class Row(NamedTuple):
    issues: list[str] | None  # detailed run: the key issues, the most relevant first, ["none"] with no event
    scope: str | None  # detailed run: company, industry, general or none
    esg: bool | None  # gate run: whether the article carries ESG information
    tokens_in: int
    tokens_out: int
    ok: bool  # False when the teacher gave no valid answer (the tokens were paid for all the same)


def read(source: str, task: str) -> dict[str, Row]:
    """The labels of a source for the question `task` ("detail" or "gate"), by article_id."""
    f = LABELS / f"{run_name(None, source, task)}.jsonl"
    if not f.exists():
        raise SystemExit(f"{f} not found; label first: uv run esgnews label batch submit --task {task} --source {source}")
    answer = "esg, NULL, NULL" if task == "gate" else "NULL, issues, scope"
    rows = duckdb.sql(f"SELECT article_id, {answer}, coalesce(prompt_tokens, 0), coalesce(completion_tokens, 0), error IS NULL FROM {latest(f)}").fetchall()
    return {r[0]: Row(r[2], r[3], r[1], r[4], r[5], r[6]) for r in rows}


def cost(tokens_in: float, tokens_out: float) -> float:
    """USD at the batch price of configs/label.toml, the same formula as the cost estimate of `label batch submit`."""
    return (tokens_in * GEMINI.price_in + tokens_out * GEMINI.price_out) / 1e6 * BATCH.discount

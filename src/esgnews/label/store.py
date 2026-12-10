"""What labeling reads and reports on: the articles of a source (the sample, the Alpaca sample or a gold set) in labeling order, and the labels written so far."""
from collections import Counter

import duckdb

from ..data.registry import GOLD_SETS, SAMPLE_SETS
from ..paths import GOLD, LABELS, sample_file
from .models import Article
from .prompt import NONE, PILLAR_OF

SOURCES = (*SAMPLE_SETS, *GOLD_SETS)  # what can be labeled: the sample, the Alpaca sample, or a gold set of data/gold/


def _file(source: str):
    if source not in SOURCES:
        raise SystemExit(f"unknown source {source}; choose from: {', '.join(SOURCES)}")
    f = sample_file(source) if source in SAMPLE_SETS else GOLD / f"{source}.parquet"
    if not f.exists():
        raise SystemExit(f"{f} not found; run: uv run esgnews data {source if source in SAMPLE_SETS else 'download ' + source + ' and then data gold ' + source}")
    return f


def latest(path) -> str:
    """SQL for the latest line of every article of a labels file (an article labeled again has several lines)."""
    return f"(SELECT * FROM read_json_auto('{path}') QUALIFY row_number() OVER (PARTITION BY article_id ORDER BY ts DESC) = 1)"


def count(source: str = "sample") -> int:
    return duckdb.sql(f"SELECT count(*) FROM read_parquet('{_file(source)}')").fetchall()[0][0]


def articles(n: int, offset: int = 0, source: str = "sample") -> list[Article]:
    """n articles of the source in labeling order, from the offset on: for the sample both parts side by side, so a prefix keeps the shares of the design."""
    f = _file(source)
    cur = duckdb.sql(f"SELECT article_id, body_id, ticker, date, title, body, part FROM read_parquet('{f}') ORDER BY \"order\", part LIMIT {n} OFFSET {offset}")
    cols = [c[0] for c in cur.description]
    return [Article.model_validate(dict(zip(cols, r))) for r in cur.fetchall()]


def status(name: str | None) -> None:
    files = [LABELS / f"{name}.jsonl"] if name else sorted(LABELS.glob("*.jsonl"))
    if not files or not all(f.exists() for f in files):
        print("no labels yet")
        return
    for f in files:
        last = f"WITH last AS {latest(f)}"
        r = duckdb.sql(f"{last} SELECT count(*), count(*) FILTER (error IS NULL), sum(prompt_tokens), sum(completion_tokens) FROM last").fetchall()[0]
        print(f"{f.name}: {r[0]} articles, {r[1]} labeled, {r[0] - r[1]} failed, {r[2] or 0:,} input and {r[3] or 0:,} output tokens")
        if f.name.startswith("gate-"):
            yes, no = duckdb.sql(f"{last} SELECT count(*) FILTER (esg), count(*) FILTER (NOT esg) FROM last WHERE error IS NULL").fetchall()[0]
            print(f"  gate: {yes} articles with ESG information, {no} without")
            continue
        rows = duckdb.sql(f"{last} SELECT issues[1], impact_type, count(*), count(*) FILTER (len(issues) > 1) FROM last WHERE error IS NULL GROUP BY 1, 2").fetchall()
        with_event = sum(n for issue, _, n, _ in rows if issue != NONE)
        print(f"  {with_event} articles with an ESG event ({sum(m for _, _, _, m in rows)} with more than one issue), {sum(n for issue, _, n, _ in rows if issue == NONE)} without")
        scopes = duckdb.sql(f"{last} SELECT scope, count(*) FROM last WHERE error IS NULL AND issues[1] != '{NONE}' GROUP BY 1 ORDER BY 2 DESC").fetchall()
        if scopes:
            print("  scope: " + ", ".join(f"{k} {v}" for k, v in scopes))
        by_pillar: dict[str, Counter] = {}
        by_issue: Counter = Counter()
        for issue, impact, n, _ in rows:
            if issue != NONE:
                by_pillar.setdefault(PILLAR_OF.get(issue, "?"), Counter())[impact] += n
                by_issue[issue] += n
        for pillar, c in by_pillar.items():
            print(f"  {pillar:<14}{sum(c.values()):>6}  " + "  ".join(f"{k} {v}" for k, v in c.most_common()))
        if by_issue:
            print("  most common issues: " + ", ".join(f"{k} {v}" for k, v in by_issue.most_common(8)))

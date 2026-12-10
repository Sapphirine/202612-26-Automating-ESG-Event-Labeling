"""The student's probability that an article carries ESG information, for a split of the data set it was trained on or a gold set, in data/predictions/<name>-<source>.parquet (article_id, p)."""
import pyarrow as pa
import pyarrow.parquet as pq

from ..data.registry import GOLD_SETS
from ..paths import MODELS, PREDICTIONS
from . import data, model
from .config import CFG, NAME

SOURCES = (*data.SPLITS, *GOLD_SETS)


def path(name: str, source: str):
    return PREDICTIONS / f"{name}-{source}.parquet"


def predict(name: str | None, source: str) -> None:
    name = name or NAME
    run = MODELS / name
    if not run.exists():
        raise SystemExit(f"{run} not found; train first: uv run esgnews train fit")
    ex = data.sample_examples(source, None, data.trained_on(name)) if source in data.SPLITS else data.gold_examples(source)
    tok = model.tokenizer(str(run))
    p = model.probabilities(model.load(str(run), CFG.model.attention, CFG.model.dropout), model.encode(tok, ex.text, CFG.model.max_length), tok.pad_token_id, CFG.fit.eval_tokens, desc=f"predict {source}")
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"article_id": ex.article_id, "p": p}), path(name, source))
    print(f"[predict] {len(p)} articles of {source}: {path(name, source)}")

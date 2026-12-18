"""The student's scores for the sets of the evaluation, kept in data/eval/scores/ and made again when the model file or the articles of a set change.

Only this module needs the GPU (and so torch); it is imported when a set has no valid scores yet. The model is loaded once for all the sets that are missing.
"""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..paths import EVAL, MODELS
from ..train import data
from ..train.config import CFG

DIR = EVAL / "scores"


def _stamp(name: str) -> bytes:
    """Identifies the weights the scores come from: size and modification time of the model file."""
    s = (MODELS / name / "model.safetensors").stat()
    return f"{s.st_size}-{s.st_mtime_ns}".encode()


def _cached(name: str, label: str, ids: list[str]) -> np.ndarray | None:
    f = DIR / f"{name}-{label}.parquet"
    if not f.exists():
        return None
    t = pq.read_table(f)
    return t["p"].to_numpy() if (t.schema.metadata or {}).get(b"model") == _stamp(name) and t["article_id"].to_pylist() == ids else None


def scores(name: str, sets: dict[str, data.Examples], redo: bool) -> dict[str, np.ndarray]:
    """The probability that each article of each set carries ESG information, in the order of the set; sets with valid saved scores are not scored again."""
    out = {label: None if redo else _cached(name, label, ex.article_id) for label, ex in sets.items()}
    todo = [label for label, p in out.items() if p is None]
    if todo:
        from ..train import model  # torch and the GPU are needed from here on

        run = MODELS / name
        tok, net = model.tokenizer(str(run)), model.load(str(run), CFG.model.attention, CFG.model.dropout)
        DIR.mkdir(parents=True, exist_ok=True)
        for label in todo:
            ex = sets[label]
            p = model.probabilities(net, model.encode(tok, ex.text, CFG.model.max_length), tok.pad_token_id, CFG.fit.eval_tokens, desc=f"score {label}")
            t = pa.table({"article_id": ex.article_id, "p": p}).replace_schema_metadata({"model": _stamp(name).decode()})
            pq.write_table(t, DIR / f"{name}-{label}.parquet")
            out[label] = p
    return out

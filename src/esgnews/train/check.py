"""A coarse check of the student: the threshold on the validation split, and what it lets through on the validation and test splits and on ESG-FTSE.

The threshold is the highest score that still lets through `target_recall` of the validation articles the teacher's detailed labels report an ESG event for. It is set on the
validation split only; the test split and ESG-FTSE are then read at that threshold. With `threshold` given, that value is read instead and no detailed labels are needed
(the figures of events are left out). Only the labeled part of the sample has detailed labels, so the events are few
(a few hundred in all), and the intervals are printed. The result is written to data/models/<name>/check.json, where the threshold is read from.
"""
import json
import math

import numpy as np
import pyarrow.parquet as pq

from ..paths import MODELS
from . import data
from .config import CFG, NAME
from .metrics import average_precision, wilson
from .predict import path, predict


def _scores(name: str, source: str, ex: data.Examples) -> np.ndarray:
    if not path(name, source).exists():
        predict(name, source)
    t = pq.read_table(path(name, source)).to_pydict()
    p = dict(zip(t["article_id"], t["p"], strict=True))
    return np.array([p[a] for a in ex.article_id])


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"found": k, "of": n, "share": round(k / n, 4) if n else None, "interval": [round(lo, 3), round(hi, 3)]}


def _read(ex: data.Examples, p: np.ndarray, tau: float, ev: set[str] | None, label: str) -> dict:
    """What the threshold does on one set: the share of articles it lets through, how many of the articles with ESG information (and of the events) it finds."""
    passed = p >= tau
    pos = ex.y == 1
    out = {"articles": len(p), "label": label, "positives": int(pos.sum()), "let_through": _rate(int(passed.sum()), len(p)),
           "positives_found": _rate(int((passed & pos).sum()), int(pos.sum())),
           "precision": round(float((passed & pos).sum() / passed.sum()), 4) if passed.any() else None,
           "average_precision": round(average_precision(ex.y, p), 4)}
    if ev is not None:
        isev = np.array([a in ev for a in ex.article_id])
        out["events_found"] = _rate(int((passed & isev).sum()), int(isev.sum()))
    return out


def check(name: str | None, threshold: float | None) -> None:
    name = name or NAME
    if not (MODELS / name).exists():
        raise SystemExit(f"{MODELS / name} not found; train first: uv run esgnews train fit")
    corpus = data.trained_on(name)
    sets = {"val": data.sample_examples("val", None, corpus), "test": data.sample_examples("test", None, corpus), "esgftse": data.gold_examples("esgftse")}
    p = {s: _scores(name, s, ex) for s, ex in sets.items()}
    if threshold is None:
        ev = data.events(corpus)
        isev = np.array([a in ev for a in sets["val"].article_id])
        scores = np.sort(p["val"][isev])[::-1]
        tau = float(scores[math.ceil(CFG.check.target_recall * len(scores)) - 1])
        basis = {"threshold_from": "events", "target_recall": CFG.check.target_recall, "val_events": int(isev.sum())}
    else:
        ev, tau, basis = None, threshold, {"threshold_from": "given"}
    report = {"name": name, "data": corpus, "threshold": tau, **basis,
              "val": _read(sets["val"], p["val"], tau, ev, "the teacher's gate answer"), "test": _read(sets["test"], p["test"], tau, ev, "the teacher's gate answer"),
              "esgftse": _read(sets["esgftse"], p["esgftse"], tau, None, "relevant (ESG-FTSE)")}
    (MODELS / name / "check.json").write_text(json.dumps(report, indent=1))

    print(f"[check] {name}: threshold {tau:.4f}, "
          + (f"the highest that keeps {CFG.check.target_recall:.0%} of the {report['val_events']} validation events" if ev is not None else "given, not set from events"))
    for s in ("val", "test", "esgftse"):
        r = report[s]
        let, found = r["let_through"], r["positives_found"]
        print(f"  {s:<8}{r['articles']:>6} articles, let through {let['share']:.1%}; of the {r['positives']} with {r['label']}, found {found['share']:.1%} {found['interval']}, "
              f"precision {r['precision']}, average precision {r['average_precision']}")
        if "events_found" in r:
            e = r["events_found"]
            print(f"          of the {e['of']} detailed events found {e['found']} ({e['share']:.1%}, interval {e['interval']})")
    print(f"[check] written to {MODELS / name / 'check.json'}")

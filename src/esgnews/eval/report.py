"""The evaluation: one run over every data set, to show that the student and the cascade work.

The cascade is the pipeline of the daily report: the student reads every article, and only what it lets through (a score at or above the threshold) goes on to the teacher's detailed labels.
Because the teacher answers an article the same way whether or not the student was asked first, the cascade is read from the two sets of answers: an article is taken by the cascade
when the student lets it through and the teacher's answer is right. Nothing is sent to the teacher here; everything is read from data/labels/, data/gold/ and data/samples/.

  1. Student      against the teacher, on the held-out test splits of the sample (FNSPID) and of the Alpaca sample
  2. ESG-FTSE     against human labels: the student and the teacher
  3. ML-ESG       against human labels: does the student in front of the teacher cost any hits
  4. Corpus       what the threshold lets through on the whole corpus, estimated from the random part of the sample, weighted by year
  5. Cost         what running the labeling over the corpus costs with the teacher alone and with the student first

The threshold is read from data/models/<name>/check.json (or given), never set here. The result is written to data/eval/report.json.
"""
import json

import duckdb
import numpy as np

from ..label.prompt import ISSUES, NONE, PILLAR_OF
from ..paths import EVAL, GOLD, MODELS, SAMPLES, sample_file
from ..train import data
from ..train.config import NAME
from ..train.metrics import average_precision
from . import labels, scores
from .measures import auc, cell, count, facts, rate, table, weighted_share


def _held_out(ex: data.Examples, p: np.ndarray, tau: float, detail: dict | None) -> dict:
    passed, pos = p >= tau, ex.y == 1
    out = {"articles": len(p), "teacher_esg": int(pos.sum()), "auc": round(auc(ex.y, p), 4), "average_precision": round(average_precision(ex.y, p), 4),
           "let_through": rate(passed.sum(), len(p)), "esg_found": rate((passed & pos).sum(), pos.sum()), "precision": round(float((passed & pos).sum() / passed.sum()), 4)}
    if detail is not None:
        has = np.array([ex_id in detail and detail[ex_id].ok for ex_id in ex.article_id])
        event = np.array([h and detail[a].issues[0] != NONE for a, h in zip(ex.article_id, has, strict=True)])
        out["detailed"] = {"articles": int(has.sum()), "events": int(event.sum()), "events_found": rate((passed & event).sum(), event.sum()), "sent_to_teacher": rate((passed & has).sum(), has.sum()),
                           "precision": round(float((passed & event).sum() / (passed & has).sum()), 4)}
    return out


def _print_held_out(rows: dict[str, dict], detail: dict) -> None:
    print("\n1. AGREEMENT OF THE STUDENT WITH THE TEACHER   (on the yes/no question 'does the article carry ESG information', for test articles the student never saw)")
    table(["set", "articles", "teacher ESG", "AUC", "avg precision", "let through", "ESG found", "precision"],
          [[k, f"{o['articles']:,}", f"{o['teacher_esg']:,}", f"{o['auc']:.3f}", f"{o['average_precision']:.3f}", cell(o["let_through"]), cell(o["esg_found"]), f"{o['precision']:.1%}"] for k, o in rows.items()])
    print(f"\n   FNSPID test, the {detail['articles']:,} articles that also have detailed labels")
    facts([("ESG events (teacher, detailed)", f"{detail['events']:,}"), ("events the student lets through", f"{count(detail['events_found'])} = {cell(detail['events_found'])}"),
           ("articles sent on to the teacher", f"{count(detail['sent_to_teacher'])} = {cell(detail['sent_to_teacher'])}"), ("precision (events among those sent)", f"{detail['precision']:.1%}")], indent=5)


def _esgftse(ex: data.Examples, p: np.ndarray, tau: float) -> dict:
    gate, detail = labels.read("esgftse", "gate"), labels.read("esgftse", "detail")
    y, n = ex.y == 1, len(ex.y)
    rows = {"student alone": p >= tau,
            "teacher gate": np.array([a in gate and gate[a].ok and bool(gate[a].esg) for a in ex.article_id]),
            "teacher detail, any issue": np.array([a in detail and detail[a].ok and detail[a].issues[0] != NONE for a in ex.article_id]),
            "teacher detail, company only": np.array([a in detail and detail[a].ok and detail[a].issues[0] != NONE and detail[a].scope == "company" for a in ex.article_id])}
    out = {k: {"flagged": int(v.sum()), "recall": rate((v & y).sum(), y.sum()), "precision": round(float((v & y).sum() / v.sum()), 4) if v.any() else None} for k, v in rows.items()}
    out["failed_answers"] = {"gate": sum(not r.ok for r in gate.values()), "detail": sum(not r.ok for r in detail.values())}
    print(f"\n2. ESG ARTICLES FOUND, AGAINST HUMAN EXPERTS   (ESG-FTSE: {n:,} articles, {int(y.sum()):,} marked relevant by two experts, kappa 0.97)")
    print("   30% of the set is relevant because its ten companies were chosen for their ESG news: recall compares with the other sets, precision does not.")
    table(["method", "found", "recall", "precision"], [[k, count(out[k]["recall"]), cell(out[k]["recall"]), f"{out[k]['precision']:.1%}"] for k in rows])
    print(f"   failed answers: gate {out['failed_answers']['gate']}, detail {out['failed_answers']['detail']}")
    return out


def _mlesg(ex: data.Examples, p: np.ndarray, tau: float) -> dict:
    detail = labels.read("mlesg1", "detail")
    gold = dict(duckdb.sql(f"SELECT article_id, issue FROM read_parquet('{GOLD / 'mlesg1.parquet'}')").fetchall())
    n, student = len(ex.article_id), p >= tau
    given = [detail[a].issues if a in detail and detail[a].ok else [] for a in ex.article_id]  # an unanswered paragraph counts as a miss
    named = [[i for i in g if i != NONE] for g in given]
    issue_hit = np.array([gold[a] in g for a, g in zip(ex.article_id, named, strict=True)])  # any of the listed issues is the expert's
    pillar_hit = np.array([PILLAR_OF[gold[a]] in {PILLAR_OF[i] for i in g} for a, g in zip(ex.article_id, named, strict=True)])  # any of them is of the expert's pillar
    chance = float(np.mean([len(g) for g in named]) / len(ISSUES))
    out = {"paragraphs": n, "student_lets_through": rate(student.sum(), n), "random_guess_of_the_issue": round(chance, 4), "teacher_said_none": int(sum(not g for g in named)),
           "failed_answers": sum(not r.ok for r in detail.values())}
    for k, hit in (("issue", issue_hit), ("pillar", pillar_hit)):
        out[k] = {"teacher alone": rate(hit.sum(), n), "student, then teacher": rate((hit & student).sum(), n)}
    print(f"\n3. HIT RATE ON THE EXPERT'S ISSUE AND PILLAR   (ML-ESG: {n} paragraphs, each with one expert key issue, so every one should pass the student)")
    facts([("student lets through", f"{count(out['student_lets_through'])} = {cell(out['student_lets_through'])}"), ("random guess (issue)", f"{chance:.1%} (the teacher lists up to 3 of {len(ISSUES)})")])
    print("\n   hit rate: share of paragraphs where the expert's label is among the teacher's answers (up to 3)")
    table(["", "teacher alone", "student, then teacher"], [[f"issue (1 of {len(ISSUES)})", cell(out["issue"]["teacher alone"]), cell(out["issue"]["student, then teacher"])],
                                                          ["pillar (E, S or G)", cell(out["pillar"]["teacher alone"]), cell(out["pillar"]["student, then teacher"])]])
    print("   human vs human: rating agencies' ESG scores correlate 0.38 to 0.71 (Berg et al., 2022); a different measure, for context")
    return out


def _corpus(ex: data.Examples, p: np.ndarray, tau: float) -> tuple[dict, np.ndarray]:
    """The sample is half random, half spread over embedding clusters (rare topics over-represented), so the test split's pass rate is not the corpus's. The random part is the news as it comes,
    except that its years are drawn in proportion to the square root of their size: each article is weighted by (bodies of its year in the corpus) / (random-part articles of that year in the test split)."""
    report = json.loads((SAMPLES / "sample.report.json").read_text())
    pool = {int(y): v["pool"] for y, v in report["random_part_per_year"].items()}
    meta = {a: (y, part) for a, y, part in duckdb.sql(f"SELECT article_id, year, part FROM read_parquet('{sample_file('sample')}')").fetchall()}
    idx = np.array([i for i, a in enumerate(ex.article_id) if meta[a][1] == "random"])
    year = np.array([meta[ex.article_id[i]][0] for i in idx])
    count_ = {y: int((year == y).sum()) for y in set(year.tolist())}
    w = np.array([pool[y] / count_[y] for y in year.tolist()])
    passed, esg = (p[idx] >= tau).astype(float), (ex.y[idx] == 1).astype(float)
    total = int(report["candidate_bodies"])
    out = {"random_part_articles": len(idx), "let_through_unweighted": rate(int(passed.sum()), len(idx)), "let_through": round(weighted_share(w, passed), 4),
           "teacher_esg": round(weighted_share(w, esg), 4), "distinct_texts": total}
    out["articles_to_teacher"] = round(out["let_through"] * total)
    print(f"\n4. SHARE OF THE CORPUS SENT TO THE TEACHER   (estimated from {len(idx):,} random test articles, weighted by year)")
    facts([("let through", f"{out['let_through']:.1%}"), ("teacher says ESG", f"{out['teacher_esg']:.1%}"), ("texts that go to the teacher", f"about {out['articles_to_teacher']:,} of {total:,}")])
    return out, idx


def _cost(ex: data.Examples, p: np.ndarray, tau: float, corpus: dict, idx: np.ndarray, detail: dict) -> dict:
    """The running cost of labeling the corpus in detail. The teacher is paid for the articles it reads: all of them when it works alone, only the passed ones when the student goes first
    (these are longer, and cost more per article). The one-off labels behind the student and the student's local GPU are not counted."""
    ids = ex.article_id
    random_labeled = [detail[ids[i]] for i in idx if ids[i] in detail and detail[ids[i]].ok]
    passed_labeled = [detail[a] for a, s in zip(ids, p >= tau, strict=True) if s and a in detail and detail[a].ok]
    per = lambda rows: labels.cost(sum(r.tokens_in for r in rows) / len(rows), sum(r.tokens_out for r in rows) / len(rows))  # noqa: E731
    c_all, c_pass = per(random_labeled), per(passed_labeled)
    n, q = corpus["distinct_texts"], corpus["let_through"]
    alone, student_first = n * c_all, q * n * c_pass
    out = {"per_article_teacher_alone": round(c_all, 5), "per_article_passed": round(c_pass, 5), "texts": n, "teacher_alone": round(alone, 2), "student_first": round(student_first, 2),
           "saving": round(1 - student_first / alone, 4)}
    print(f"\n5. RUNNING COST OF LABELING THE CORPUS, TEACHER ALONE AGAINST STUDENT FIRST   ({n:,} texts; measured tokens at the batch price of configs/label.toml, not an estimate)")
    facts([("teacher alone", f"${alone:,.0f}"), ("student first", f"${student_first:,.0f}"), ("saving", f"{out['saving']:.0%}")])
    print("   running cost only: the student runs on the local GPU and is not priced; per-article prices are not weighted by year")
    return out


def evaluate(name: str | None, threshold: float | None, redo: bool) -> None:
    name = name or NAME
    if not (MODELS / name).exists():
        raise SystemExit(f"{MODELS / name} not found; train first: uv run esgnews train fit")
    if threshold is None:
        check = MODELS / name / "check.json"
        if not check.exists():
            raise SystemExit(f"{check} not found; run: uv run esgnews train check, or give --threshold")
        threshold = json.loads(check.read_text())["threshold"]
    sets = {"fnspid_test": data.sample_examples("test", None, "sample"), "alpaca_test": data.sample_examples("test", None, "alpaca"),
            "esgftse": data.gold_examples("esgftse"), "mlesg1": data.gold_examples("mlesg1")}
    print(f"[eval] student {name} (the small model), trained on {data.trained_on(name)}, threshold {threshold:.4f}; the teacher is the LLM")
    p = scores.scores(name, sets, redo)
    detail = labels.read("sample", "detail")
    report: dict = {"name": name, "trained_on": data.trained_on(name), "threshold": threshold}
    report["fnspid_test"] = _held_out(sets["fnspid_test"], p["fnspid_test"], threshold, detail)
    report["alpaca_test"] = _held_out(sets["alpaca_test"], p["alpaca_test"], threshold, None)
    _print_held_out({"FNSPID sample, test": report["fnspid_test"], "Alpaca sample, test": report["alpaca_test"]}, report["fnspid_test"]["detailed"])
    report["esgftse"] = _esgftse(sets["esgftse"], p["esgftse"], threshold)
    report["mlesg1"] = _mlesg(sets["mlesg1"], p["mlesg1"], threshold)
    report["corpus"], random_part = _corpus(sets["fnspid_test"], p["fnspid_test"], threshold)
    report["cost"] = _cost(sets["fnspid_test"], p["fnspid_test"], threshold, report["corpus"], random_part, detail)
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / "report.json").write_text(json.dumps(report, indent=1))
    print(f"\n[eval] written to {EVAL / 'report.json'}")

"""The steps of a day and the command line. The pipeline runs every hour for the current New York day, so a step handles only the articles that no earlier run has processed.
A step reads the files the one before it wrote in <work>/<report date>/ and writes its own, so a step can be run again alone:

  fetch    raw.jsonl       every article Alpaca has created in the New York day so far, as returned
  dedup    articles.jsonl  the new ones: one article per Alpaca id and per text, without those processed before and without texts that are too short
  score    scored.jsonl    the new articles with their student score; passed.jsonl: those above the threshold
  label    labeled.jsonl   the articles the LLM found to carry ESG content, with issues, scope, impact type and summary; answered.json: the ids it answered
  load     (database)      adds the new articles to the report of the day and updates its counts

Command line (from the root):  uv run esgnews-daily init-db | run DATE [--step NAME] | backfill FROM TO | reset DATE | airflow [ARGS]
"""
import argparse
import json
import os
import sys
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

from . import db
from .config import settings
from .models import Article, Labeled

STEPS = ("fetch", "dedup", "score", "label", "load")


def work_dir(day: date) -> Path:
    path = settings.daily_work / day.isoformat()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write(path: Path, rows) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def fetch(day: date) -> None:
    from . import alpaca
    raw = alpaca.fetch(day)
    _write(work_dir(day) / "raw.jsonl", raw)
    print(f"[fetch {day}] {len(raw)} articles")


def dedup(day: date) -> None:
    from . import alpaca
    conn = db.connect()
    seen_ids, seen_hashes = db.known(conn)
    conn.close()
    kept, dropped = [], {"short": 0, "processed": 0, "same_text": 0}
    for raw in _read(work_dir(day) / "raw.jsonl"):
        a = alpaca.parse(raw)
        if a is None:
            dropped["short"] += 1
        elif a.id in seen_ids or a.body_hash in seen_hashes:
            dropped["processed" if a.id in seen_ids else "same_text"] += 1
        else:
            seen_ids.add(a.id)
            seen_hashes.add(a.body_hash)
            kept.append(a)
    _write(work_dir(day) / "articles.jsonl", [a.model_dump(mode="json") for a in kept])
    print(f"[dedup {day}] {len(kept)} new articles; dropped {dropped}")


def score(day: date) -> None:
    from . import student
    articles = [Article(**r) for r in _read(work_dir(day) / "articles.jsonl")]
    scores = student.score(articles) if articles else []
    scored = [a.model_copy(update={"student_score": float(s)}) for a, s in zip(articles, scores, strict=True)]
    passed = [a for a in scored if a.student_score > settings.threshold]
    _write(work_dir(day) / "scored.jsonl", [a.model_dump(mode="json") for a in scored])
    _write(work_dir(day) / "passed.jsonl", [a.model_dump(mode="json") for a in passed])
    print(f"[score {day}] {len(passed)} of {len(scored)} new articles above {settings.threshold}")


def label(day: date) -> None:
    from . import teacher
    conn = db.connect()
    issue_id = db.issue_ids(conn)
    conn.close()
    teacher.check_issues(set(issue_id))
    articles = [Article(**r) for r in _read(work_dir(day) / "passed.jsonl")]
    kept, none, failed = teacher.label(articles, issue_id) if articles else ([], 0, [])
    _write(work_dir(day) / "labeled.jsonl", [x.model_dump(mode="json") for x in kept])
    no_answer = set(failed)
    (work_dir(day) / "answered.json").write_text(json.dumps([a.id for a in articles if a.id not in no_answer]))
    print(f"[label {day}] {len(kept)} with ESG content, {none} without, {len(failed)} without a valid answer (tried again next hour)")
    if articles and len(failed) / len(articles) > settings.max_failed:
        raise RuntimeError(f"{len(failed)} of {len(articles)} answers are invalid; run the step again")


def load(day: date) -> None:
    scored = [Article(**r) for r in _read(work_dir(day) / "scored.jsonl")]
    passed = {r["id"] for r in _read(work_dir(day) / "passed.jsonl")}
    answered = set(json.loads((work_dir(day) / "answered.json").read_text()))
    labeled = [Labeled(**r) for r in _read(work_dir(day) / "labeled.jsonl")]
    conn = db.connect()
    added = db.add(conn, day, scored, passed, answered, labeled, settings.model_version)
    conn.close()
    print(f"[load {day}] {added} articles added to the report in {settings.daily_db}")


STEP: dict[str, Callable[[date], None]] = {"fetch": fetch, "dedup": dedup, "score": score, "label": label, "load": load}


def main() -> None:
    p = argparse.ArgumentParser(prog="esgnews-daily")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("init-db", help="create the database from db/schema.sql")
    r = sub.add_parser("run", help="run the steps for one report date (New York date); only articles not processed before are added")
    r.add_argument("date", type=date.fromisoformat)
    r.add_argument("--step", choices=STEPS, help="only this step; default all, in order")
    b = sub.add_parser("backfill", help="run all steps for each date from FROM to TO, both included")
    b.add_argument("first", type=date.fromisoformat)
    b.add_argument("last", type=date.fromisoformat)
    z = sub.add_parser("reset", help="forget one date (report, articles, processed), so that the next run does it all again")
    z.add_argument("date", type=date.fromisoformat)
    a = sub.add_parser("airflow", help="start Airflow with this project's DAG and settings (default: standalone); other arguments go to the airflow command")
    a.add_argument("airflow_args", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.command == "init-db":
        db.connect().close()
        print(f"{settings.daily_db} is ready")
    elif args.command == "run":
        for step in [args.step] if args.step else STEPS:
            STEP[step](args.date)
    elif args.command == "airflow":
        os.environ["AIRFLOW_HOME"] = str(settings.airflow_home)
        os.environ["AIRFLOW__CORE__DAGS_FOLDER"] = str(settings.dags_folder)
        os.environ.setdefault("AIRFLOW__CORE__LOAD_EXAMPLES", "False")
        settings.airflow_home.mkdir(parents=True, exist_ok=True)  # the login of the web page, instead of the random password Airflow makes at every start
        passwords = settings.airflow_home / "simple_auth_manager_passwords.json"
        passwords.write_text(json.dumps({settings.airflow_user: settings.airflow_password}))
        os.environ["AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_USERS"] = f"{settings.airflow_user}:admin"
        os.environ["AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_PASSWORDS_FILE"] = str(passwords)
        airflow = str(Path(sys.executable).with_name("airflow"))  # the command installed in this environment
        os.execv(airflow, [airflow, *(args.airflow_args or ["standalone"])])
    elif args.command == "reset":
        conn = db.connect()
        db.reset_day(conn, args.date)
        conn.close()
        print(f"{args.date} is forgotten; run it again to rebuild")
    else:
        for i in range((args.last - args.first).days + 1):
            for step in STEPS:
                STEP[step](args.first + timedelta(days=i))


if __name__ == "__main__":
    main()

"""The SQLite database of the report (schema: db/schema.sql). The pipeline is its only writer."""
import sqlite3
from datetime import UTC, date, datetime

from .config import SCHEMA, settings
from .models import Article, Labeled


def connect() -> sqlite3.Connection:
    """The database, created from the schema when it does not exist; foreign keys on, write-ahead log so that the API can read during a write."""
    settings.daily_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.daily_db, timeout=60)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA.read_text(encoding="utf-8"))
    return conn


def issue_ids(conn: sqlite3.Connection) -> dict[str, str]:
    """Issue name -> id."""
    return dict(conn.execute("SELECT name, id FROM issues"))


def known(conn: sqlite3.Connection) -> tuple[set[str], set[str]]:
    """The ids and the text hashes of all articles processed so far, kept or not."""
    rows = conn.execute("SELECT id, body_hash FROM processed").fetchall()
    return {r[0] for r in rows}, {r[1] for r in rows}


def add(conn: sqlite3.Connection, day: date, scored: list[Article], passed: set[str], answered: set[str], labeled: list[Labeled], model_version: str) -> int:
    """Add what this run found for `day`, in one transaction, and bring the counts of the report up to date; the number of articles added to the report.
    `scored` are the new articles with their student score, `passed` the ids above the threshold, `answered` the ids of those the LLM answered, `labeled` the ones with ESG content.
    An article that passed but got no answer is not marked as processed, so that the next hour tries it again."""
    d, now = day.isoformat(), datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    esg = {x.article.id for x in labeled}
    with conn:
        conn.execute("INSERT OR IGNORE INTO reports (report_date, fetched, passed, article_count, model_version, updated_at) VALUES (?, 0, 0, 0, ?, ?)", (d, model_version, now))
        for a in scored:
            if a.id in passed and a.id not in answered:
                continue
            conn.execute("INSERT INTO processed VALUES (?, ?, ?, ?, ?, ?)", (a.id, a.body_hash, d, a.student_score, a.id in passed, a.id in esg))
        for x in labeled:
            a = x.article
            conn.execute("INSERT INTO articles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         (a.id, d, a.title, a.source, a.url, a.published_at, x.scope, x.impact_type, x.summary, a.student_score, a.body_hash))
            conn.executemany("INSERT INTO article_issues VALUES (?, ?, ?)", [(a.id, issue, rank) for rank, issue in enumerate(x.issues, 1)])
        conn.execute("UPDATE reports SET fetched = (SELECT count(*) FROM processed WHERE report_date = :d), passed = (SELECT coalesce(sum(passed), 0) FROM processed WHERE report_date = :d), "
                     "article_count = (SELECT count(*) FROM articles WHERE report_date = :d), model_version = :m, updated_at = :t WHERE report_date = :d", {"d": d, "m": model_version, "t": now})
    return len(labeled)


def reset_day(conn: sqlite3.Connection, day: date) -> None:
    """Forget a day: its report, articles and processed articles, so that the next run does it all again (after a change of the prompt or the threshold)."""
    with conn:
        conn.execute("DELETE FROM processed WHERE report_date = ?", (day.isoformat(),))
        conn.execute("DELETE FROM reports WHERE report_date = ?", (day.isoformat(),))  # the articles and their issues go with it

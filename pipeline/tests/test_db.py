"""The incremental load: what one hour adds, and what the next hour must not do again."""
from datetime import date

import pytest

from esgnews_daily import db
from esgnews_daily.config import settings
from esgnews_daily.models import Article, Labeled

DAY = date(2026, 12, 8)


def article(n: int, score: float) -> Article:
    return Article(id=f"alpaca-{n}", body_hash=f"hash{n}", title=f"title {n}", body="body", source="s", url="https://example.com", published_at="2026-12-08T15:00:00Z", report_date=DAY, student_score=score)


def labeled(a: Article) -> Labeled:
    return Labeled(article=a, issues=["carbon_emissions"], scope="company", impact_type="risk", summary="a summary")


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "daily_db", tmp_path / "daily.db")
    c = db.connect()
    yield c
    c.close()


def counts(conn) -> tuple:
    return conn.execute("SELECT fetched, passed, article_count FROM reports WHERE report_date = '2026-12-08'").fetchone()


def test_hours_add_to_the_report(conn):
    low, kept, none = article(1, 0.2), article(2, 0.9), article(3, 0.8)
    db.add(conn, DAY, [low, kept, none], {kept.id, none.id}, {kept.id, none.id}, [labeled(kept)], "v1")
    assert counts(conn) == (3, 2, 1)
    ids, hashes = db.known(conn)
    assert ids == {"alpaca-1", "alpaca-2", "alpaca-3"} and "hash3" in hashes  # also the ones that were not kept are never processed again

    later = article(4, 0.95)
    db.add(conn, DAY, [later], {later.id}, {later.id}, [labeled(later)], "v1")
    assert counts(conn) == (4, 3, 2)
    assert conn.execute("SELECT count(*) FROM article_issues").fetchone()[0] == 2


def test_an_article_without_an_answer_is_tried_again(conn):
    a = article(5, 0.9)
    db.add(conn, DAY, [a], {a.id}, set(), [], "v1")  # passed, but the LLM gave no valid answer
    assert counts(conn) == (0, 0, 0)
    assert db.known(conn) == (set(), set())
    db.add(conn, DAY, [a], {a.id}, {a.id}, [labeled(a)], "v1")  # the next hour
    assert counts(conn) == (1, 1, 1)


def test_reset_day(conn):
    a = article(6, 0.9)
    db.add(conn, DAY, [a], {a.id}, {a.id}, [labeled(a)], "v1")
    db.reset_day(conn, DAY)
    assert conn.execute("SELECT count(*) FROM reports").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM articles").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM article_issues").fetchone()[0] == 0
    assert db.known(conn) == (set(), set())

"""A small database made from db/schema.sql, and a client that reads it."""
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app

SCHEMA = Path(__file__).resolve().parents[2] / "db" / "schema.sql"

# id, report_date, title, source, published_at, scope, impact_type, summary, score, issues
ARTICLES = [
    ("a1", "2026-12-07", "Utility cuts carbon", "fiscal.ai", "2026-12-07T15:00:00Z", "company", "opportunity", "A utility lowers emissions.", 0.91, ["carbon_emissions", "board"]),
    ("a2", "2026-12-07", "Strike at plant", "fiscal.ai", "2026-12-07T18:30:00Z", "company", "risk", "Workers strike at a plant, 100% stopped.", 0.80, ["labor_management"]),
    ("a3", "2026-12-08", "New SEC rule", "other", "2026-12-08T14:00:00Z", "general", "cannot_distinguish", "The SEC adopts a disclosure rule.", 0.75, ["accounting"]),
]


@pytest.fixture
def db_path(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "daily.db"
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA.read_text(encoding="utf-8"))
    conn.execute("PRAGMA foreign_keys = ON")
    for day, fetched, passed, count in (("2026-12-07", 120, 30, 2), ("2026-12-08", 100, 25, 1), ("2026-12-09", 90, 20, 0)):
        conn.execute("INSERT INTO reports VALUES (?, ?, ?, ?, 'test', '2026-12-10T00:00:00Z')", (day, fetched, passed, count))
    for i, (aid, day, title, source, at, scope, impact, summary, score, issues) in enumerate(ARTICLES):
        conn.execute("INSERT INTO articles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (aid, day, title, source, f"https://example.com/{aid}", at, scope, impact, summary, score, f"hash{i}"))
        conn.executemany("INSERT INTO article_issues VALUES (?, ?, ?)", [(aid, issue, rank) for rank, issue in enumerate(issues, 1)])
    conn.commit()
    conn.close()
    monkeypatch.setattr(settings, "daily_db", path)
    return path


@pytest.fixture
def client(db_path) -> TestClient:
    return TestClient(app)

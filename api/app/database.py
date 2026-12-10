"""The connection of a request: SQLite, opened read-only, so that the API cannot change the data."""
import sqlite3
from collections.abc import Iterator

from fastapi import HTTPException

from .config import settings


def get_conn() -> Iterator[sqlite3.Connection]:
    path = settings.daily_db
    if not path.exists():
        raise HTTPException(503, f"database {path} not found; the pipeline has not run yet")
    # one connection per request, but FastAPI may run the dependency and the endpoint in different threads of its pool, so SQLite's same-thread check must be off
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()

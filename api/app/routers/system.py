"""/health and /meta."""
import sqlite3
from typing import get_args

from fastapi import APIRouter, Depends

from ..database import get_conn
from ..schemas import Health, ImpactType, Issue, Meta, Scope

router = APIRouter(tags=["system"])


@router.get("/health", response_model=Health)
def health(conn: sqlite3.Connection = Depends(get_conn)):
    last = conn.execute("SELECT report_date, model_version FROM reports ORDER BY report_date DESC LIMIT 1").fetchone()
    return Health(status="ok", latest_report_date=last["report_date"] if last else None, model_version=last["model_version"] if last else None)


@router.get("/meta", response_model=Meta)
def meta(conn: sqlite3.Connection = Depends(get_conn)):
    """The 35 key issues, the scopes and the impact types, for building the filters."""
    rows = conn.execute("SELECT id, name, pillar FROM issues ORDER BY rowid").fetchall()
    return Meta(issues=[Issue(**r) for r in rows], scopes=list(get_args(Scope)), impact_types=list(get_args(ImpactType)))

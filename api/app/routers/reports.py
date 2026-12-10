"""/reports: the days that have a report, and the header of one day."""
import sqlite3
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from ..database import get_conn
from ..schemas import Report, ReportList

router = APIRouter(prefix="/reports", tags=["reports"])


@router.get("", response_model=ReportList)
def list_reports(from_: Annotated[date | None, Query(alias="from")] = None, to: date | None = None,
                 limit: Annotated[int, Query(ge=1, le=200)] = 50, offset: Annotated[int, Query(ge=0)] = 0,
                 conn: sqlite3.Connection = Depends(get_conn)):
    """The dates that have a report, newest first."""
    where, args = [], []
    if from_:
        where.append("report_date >= ?")
        args.append(from_.isoformat())
    if to:
        where.append("report_date <= ?")
        args.append(to.isoformat())
    clause = f"WHERE {' AND '.join(where)}" if where else ""
    total = conn.execute(f"SELECT count(*) FROM reports {clause}", args).fetchone()[0]
    rows = conn.execute(f"SELECT report_date AS date, article_count FROM reports {clause} ORDER BY report_date DESC LIMIT ? OFFSET ?", [*args, limit, offset]).fetchall()
    return ReportList(total=total, limit=limit, offset=offset, items=[dict(r) for r in rows])


@router.get("/{report_date}", response_model=Report)
def get_report(report_date: date, conn: sqlite3.Connection = Depends(get_conn)):
    day = report_date.isoformat()
    head = conn.execute("SELECT fetched, passed, article_count FROM reports WHERE report_date = ?", (day,)).fetchone()
    if head is None:
        raise HTTPException(404, f"no report for {day}")

    def counts(sql: str) -> dict[str, int]:
        return {k: n for k, n in conn.execute(sql, (day,)).fetchall()}

    return Report(date=report_date, **dict(head),
                  by_issue=counts("SELECT i.issue_id, count(*) FROM article_issues i JOIN articles a ON a.id = i.article_id WHERE a.report_date = ? GROUP BY i.issue_id ORDER BY 2 DESC"),
                  by_scope=counts("SELECT scope, count(*) FROM articles WHERE report_date = ? GROUP BY scope ORDER BY 2 DESC"),
                  by_impact=counts("SELECT impact_type, count(*) FROM articles WHERE report_date = ? GROUP BY impact_type ORDER BY 2 DESC"))

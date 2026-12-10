"""/articles: the articles of the reports, filtered and paged."""
import sqlite3
from datetime import date
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from ..database import get_conn
from ..schemas import Article, ArticlePage, ImpactType, Pillar, Scope

router = APIRouter(prefix="/articles", tags=["articles"])

ORDER = {"published_desc": "a.published_at DESC, a.id", "score_desc": "a.student_score DESC, a.id"}


def _like(text: str) -> str:
    return "%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


@router.get("", response_model=ArticlePage)
def list_articles(report_date: date | None = None, from_: Annotated[date | None, Query(alias="from")] = None, to: date | None = None,
                  issue: Annotated[list[str] | None, Query()] = None, pillar: Pillar | None = None, scope: Scope | None = None,
                  impact_type: ImpactType | None = None, source: str | None = None, q: str | None = None,
                  sort: Literal["published_desc", "score_desc"] = "published_desc",
                  limit: Annotated[int, Query(ge=1, le=200)] = 50, offset: Annotated[int, Query(ge=0)] = 0,
                  conn: sqlite3.Connection = Depends(get_conn)):
    """The articles that match all the given filters; `issue` may repeat and matches an article that has any of the given issues."""
    where, args = [], []
    if report_date:
        where.append("a.report_date = ?")
        args.append(report_date.isoformat())
    if from_:
        where.append("a.report_date >= ?")
        args.append(from_.isoformat())
    if to:
        where.append("a.report_date <= ?")
        args.append(to.isoformat())
    if issue:
        known = {r[0] for r in conn.execute("SELECT id FROM issues")}
        if unknown := sorted(set(issue) - known):
            raise HTTPException(422, f"unknown issue: {', '.join(unknown)}")
        where.append(f"a.id IN (SELECT article_id FROM article_issues WHERE issue_id IN ({','.join('?' * len(issue))}))")
        args += issue
    if pillar:
        where.append("a.id IN (SELECT ai.article_id FROM article_issues ai JOIN issues i ON i.id = ai.issue_id WHERE i.pillar = ?)")
        args.append(pillar)
    for column, value in (("scope", scope), ("impact_type", impact_type), ("source", source)):
        if value:
            where.append(f"a.{column} = ?")
            args.append(value)
    if q:
        where.append("(a.title LIKE ? ESCAPE '\\' OR a.summary LIKE ? ESCAPE '\\')")
        args += [_like(q)] * 2
    clause = f"WHERE {' AND '.join(where)}" if where else ""

    total = conn.execute(f"SELECT count(*) FROM articles a {clause}", args).fetchone()[0]
    rows = conn.execute(f"SELECT a.* FROM articles a {clause} ORDER BY {ORDER[sort]} LIMIT ? OFFSET ?", [*args, limit, offset]).fetchall()

    issues: dict[str, list[tuple[str, str]]] = {r["id"]: [] for r in rows}
    if rows:
        links = conn.execute(f"SELECT ai.article_id, ai.issue_id, i.pillar FROM article_issues ai JOIN issues i ON i.id = ai.issue_id "
                             f"WHERE ai.article_id IN ({','.join('?' * len(rows))}) ORDER BY ai.rank", [r["id"] for r in rows]).fetchall()
        for article_id, issue_id, issue_pillar in links:
            issues[article_id].append((issue_id, issue_pillar))
    items = [Article(**{k: r[k] for k in ("id", "title", "source", "url", "published_at", "report_date", "scope", "impact_type", "summary", "student_score")},
                     issues=[i for i, _ in issues[r["id"]]], pillars=sorted({p for _, p in issues[r["id"]]}, key="ESG".index))
             for r in rows]
    return ArticlePage(total=total, limit=limit, offset=offset, items=items)

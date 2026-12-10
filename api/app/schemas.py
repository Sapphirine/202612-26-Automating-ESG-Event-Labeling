"""The JSON of the API: what each endpoint returns."""
from datetime import date
from typing import Literal

from pydantic import BaseModel

Pillar = Literal["E", "S", "G"]
Scope = Literal["company", "industry", "general"]
ImpactType = Literal["opportunity", "risk", "cannot_distinguish"]


class Health(BaseModel):
    status: str
    latest_report_date: date | None
    model_version: str | None


class Issue(BaseModel):
    id: str
    name: str
    pillar: Pillar


class Meta(BaseModel):
    issues: list[Issue]
    scopes: list[Scope]
    impact_types: list[ImpactType]


class ReportItem(BaseModel):
    date: date
    article_count: int


class ReportList(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[ReportItem]


class Report(BaseModel):
    date: date
    fetched: int  # distinct articles fetched for the day
    passed: int  # articles the prefilter let through
    article_count: int  # articles with ESG content, those of /articles
    by_issue: dict[str, int]  # issue id -> articles; an article counts for each of its issues
    by_scope: dict[str, int]
    by_impact: dict[str, int]


class Article(BaseModel):
    id: str
    title: str
    source: str | None
    url: str
    published_at: str  # UTC, ISO 8601 with Z
    report_date: date
    issues: list[str]  # 1 to 3 issue ids, the most relevant first
    pillars: list[Pillar]
    scope: Scope
    impact_type: ImpactType
    summary: str
    student_score: float  # for debugging only; the frontend must not show or use it


class ArticlePage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[Article]

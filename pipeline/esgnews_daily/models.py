"""The data that moves between the steps of a day."""
from datetime import date

from pydantic import BaseModel


class Article(BaseModel):
    id: str  # alpaca-<Alpaca id>
    body_hash: str  # of the text; the same text is one article
    title: str
    body: str
    source: str | None
    url: str
    published_at: str  # UTC, ISO 8601 with Z
    report_date: date  # New York date of published_at
    student_score: float | None = None


class Labeled(BaseModel):
    """An article the LLM found to carry ESG content, with its answer."""
    article: Article
    issues: list[str]  # issue ids, the most relevant first
    scope: str
    impact_type: str
    summary: str

"""The data that moves through labeling: an article of the sample or of a gold set, and the line written for each result."""
import time
from datetime import date as Day

from pydantic import BaseModel, Field


class Article(BaseModel):
    article_id: str
    body_id: str
    ticker: str | None = None  # the gold set has no ticker and no date
    date: Day | None = None
    title: str
    body: str
    part: str  # random, coverage or gold


class Record(BaseModel):
    """One line of data/labels/<name>.jsonl. The answer fields are empty when `error` is set."""
    article_id: str
    body_id: str
    model: str
    issue: str | None = None  # MSCI key issue of the main event, or "none"
    impact_type: str | None = None  # opportunity, risk or cannot_distinguish; "none" with no event
    error: str | None = None
    raw: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ts: float = Field(default_factory=time.time)

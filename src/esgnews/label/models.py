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
    issues: list[str] = Field(default_factory=list)  # MSCI key issues of the article, the most relevant first; ["none"] with no event
    scope: str | None = None  # whom the article is about: company, industry or general; "none" with no ESG matter
    impact_type: str | None = None  # opportunity, risk or cannot_distinguish; "none" with no event
    esg: bool | None = None  # the answer of the gate question (whether the article carries ESG information); empty in a detailed label
    error: str | None = None
    raw: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ts: float = Field(default_factory=time.time)

"""configs/data.toml as validated models."""
import re
from datetime import date

from pydantic import Field, field_validator, model_validator

from ..settings import Section, load


class Download(Section):
    conns: int = Field(ge=1)
    chunk_mb: int = Field(ge=1)
    block_mb: int = Field(ge=1)
    retries: int = Field(ge=1)


class Stage(Section):
    memory_limit: str
    threads: int = Field(ge=1)
    compression: str
    row_group_size: int = Field(ge=1)
    sample_titles: int = Field(ge=0)
    keep_columns: list[str]


class Filter(Section):
    require_ticker: bool
    min_title_chars: int = Field(ge=0)
    min_body_chars: int = Field(ge=0)
    max_cyrillic_share: float = Field(ge=0, le=1)
    date_min: str  # ISO date, "" = off
    date_max: str

    @field_validator("date_min", "date_max")
    @classmethod
    def _iso_date(cls, v: str) -> str:
        if v:
            date.fromisoformat(v)
        return v


class Subset(Section):
    tickers: list[str]

    @field_validator("tickers")
    @classmethod
    def _symbols(cls, v: list[str]) -> list[str]:
        if not all(re.fullmatch(r"[A-Z0-9.\-]+", t) for t in v):
            raise ValueError("subset.tickers must be upper-case ticker symbols")
        return v


class Embeddings(Section):
    shard_rows: int = Field(ge=1)


class Sample(Section):
    size: int = Field(ge=1)
    random_share: float = Field(ge=0, le=1)
    min_body_chars: int = Field(ge=0)
    year_exponent: float = Field(ge=0)
    ticker_cap: float = Field(gt=0, le=1)
    dup_cos: float = Field(gt=0, le=1)
    clusters: int = Field(ge=1)
    cluster_fit_rows: int = Field(ge=1)
    cluster_iters: int = Field(ge=1)
    seed: int


class Split(Section):
    val_share: float = Field(ge=0, lt=1)
    test_share: float = Field(ge=0, lt=1)
    group_cos: float = Field(gt=0, le=1)
    max_group: int = Field(ge=1)
    seed: int  # orders the groups with equally rare issues

    @model_validator(mode="after")
    def _room_for_training(self) -> "Split":
        if self.val_share + self.test_share >= 1:
            raise ValueError("val_share + test_share must be below 1")
        return self


class Alpaca(Section):
    start: str  # first day of the archive that is fetched (ISO date, UTC)
    requests_per_minute: int = Field(ge=1)
    threads: int = Field(ge=1)
    size: int = Field(ge=1)
    min_body_chars: int = Field(ge=0)
    seed: int

    @field_validator("start")
    @classmethod
    def _iso_date(cls, v: str) -> str:
        date.fromisoformat(v)
        return v


class Config(Section):
    download: Download
    stage: Stage
    filter: Filter
    subset: Subset
    embeddings: Embeddings
    sample: Sample
    split: Split
    alpaca: Alpaca


CFG = load("data", Config)

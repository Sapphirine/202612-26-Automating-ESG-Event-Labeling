"""configs/label.toml as validated models."""
from typing import Literal

from pydantic import Field, field_validator

from ..settings import Section, load


class Task(Section):
    issues: dict[str, list[str]]  # key issues by pillar
    max_issues: int = Field(ge=1)  # most key issues in one answer
    scopes: list[str]  # values of "scope"
    impact_types: list[str]  # values of "impact_type"
    instruction: str  # the system message

    @field_validator("issues")
    @classmethod
    def _distinct_issues(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        names = [i for issues in v.values() for i in issues]
        if not names or len(set(names)) != len(names):
            raise ValueError("issues must be a non-empty list of distinct names")
        return v

    @field_validator("impact_types", "scopes")
    @classmethod
    def _distinct_values(cls, v: list[str]) -> list[str]:
        if not v or len(set(v)) != len(v):
            raise ValueError("impact_types and scopes must be non-empty lists of distinct names")
        return v


class Gate(Section):
    instruction: str  # the system message of the yes/no question


class Run(Section):
    chars: int = Field(ge=0)  # characters of the article text sent; 0 sends it whole
    max_tokens: int = Field(gt=0)
    temperature: float = Field(ge=0)


class Gemini(Section):
    project: str
    location: str
    model: str
    thinking: Literal["minimal", "low", "medium", "high", "xhigh"]
    price_in: float = Field(ge=0)  # USD per million input tokens
    price_out: float = Field(ge=0)  # USD per million output tokens, thinking included


class Batch(Section):
    bucket: str
    prefix: str
    chunk: int = Field(ge=1)
    discount: float = Field(gt=0, le=1)


class Config(Section):
    task: Task
    gate: Gate
    run: Run
    gemini: Gemini
    batch: Batch


CFG = load("label", Config)
TASK, GATE, RUN, GEMINI, BATCH = CFG.task, CFG.gate, CFG.run, CFG.gemini, CFG.batch

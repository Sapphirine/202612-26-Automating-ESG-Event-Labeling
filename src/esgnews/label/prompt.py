"""What the teacher is asked and how its answer is read: the instruction and the answer model follow [task] of configs/label.toml."""
from typing import Literal

from pydantic import BaseModel, ValidationError, create_model, model_validator

from .config import RUN, TASK
from .models import Article, Record

NONE = "none"  # the answer for an article that reports no ESG event
ISSUES = [i for issues in TASK.issues.values() for i in issues]
PILLAR_OF = {i: pillar for pillar, issues in TASK.issues.items() for i in issues}

SYSTEM = TASK.instruction + "\n\nThe key issues, by pillar:\n" + "\n".join(f"- {p}: {', '.join(v)}" for p, v in TASK.issues.items())


class _Answer(BaseModel):
    @model_validator(mode="after")
    def _both_or_neither(self):
        if (self.issue == NONE) != (self.impact_type == NONE):
            raise ValueError('"issue" and "impact_type" must both be "none", or neither')
        return self


Label: type[BaseModel] = create_model(  # the answer the teacher must give
    "Label", __base__=_Answer, issue=(Literal[tuple([*ISSUES, NONE])], ...), impact_type=(Literal[tuple([*TASK.impact_types, NONE])], ...))
SCHEMA = Label.model_json_schema()


def user(a: Article) -> str:
    """The message for one article: date, title and text, cut at [run] chars when that is set; a missing date or title is left out (the gold set has neither).
    The article's ticker is not sent."""
    body = a.body[:RUN.chars] if RUN.chars > 0 else a.body
    head = "\n".join(line for line in (f"Date: {a.date}" if a.date else "", f"Title: {a.title}" if a.title else "") if line)
    return f"{head}\n\n{body}" if head else body


def parse(text: str) -> BaseModel:
    """The answer as a Label; ValueError (pydantic's ValidationError) when it is not valid JSON of that shape."""
    t = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return Label.model_validate_json(t)


def apply(rec: Record, text: str) -> Record:
    """`rec` with the answer in `text` filled in, or with `error` set when the text is not a valid answer."""
    try:
        return rec.model_copy(update=parse(text).model_dump())
    except ValidationError as e:
        return rec.model_copy(update={"error": f"invalid answer: {str(e)[:400]}"})

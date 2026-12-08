"""What the teacher is asked and how its answer is read. Two questions: "detail" (the key issues, scope and impact of an article, [task] of configs/label.toml)
and "gate" (whether the article carries ESG information at all, [gate])."""
from typing import Literal, NamedTuple

from pydantic import BaseModel, Field, ValidationError, create_model, model_validator

from .config import GATE, RUN, TASK
from .models import Article, Record

NONE = "none"  # the answer for an article that reports no ESG event
ISSUES = [i for issues in TASK.issues.values() for i in issues]
PILLAR_OF = {i: pillar for pillar, issues in TASK.issues.items() for i in issues}

KEY_ISSUES = "\n\nThe key issues, by pillar:\n" + "\n".join(f"{p}:\n" + "\n".join(f"- {i}" for i in issues) for p, issues in TASK.issues.items())


class _Answer(BaseModel):
    @model_validator(mode="after")
    def _consistent(self):
        if len(set(self.issues)) != len(self.issues):
            raise ValueError('"issues" must not repeat an issue')
        if NONE in self.issues and len(self.issues) > 1:
            raise ValueError('"none" must be the only entry of "issues"')
        if len({self.issues == [NONE], self.scope == NONE, self.impact_type == NONE}) > 1:
            raise ValueError('"issues", "scope" and "impact_type" must all be "none", or none of them')
        return self


Label: type[BaseModel] = create_model(  # the answer the teacher must give
    "Label", __base__=_Answer, issues=(list[Literal[tuple([*ISSUES, NONE])]], Field(min_length=1, max_length=TASK.max_issues)),
    scope=(Literal[tuple([*TASK.scopes, NONE])], ...), impact_type=(Literal[tuple([*TASK.impact_types, NONE])], ...))


class Verdict(BaseModel):  # the answer of the gate question
    esg: bool


class Question(NamedTuple):
    system: str  # the system message
    answer: type[BaseModel]  # the answer the teacher must give
    schema: dict


QUESTIONS = {"detail": Question(TASK.instruction.format(max_issues=TASK.max_issues) + KEY_ISSUES, Label, Label.model_json_schema()),
             "gate": Question(GATE.instruction + KEY_ISSUES, Verdict, Verdict.model_json_schema())}


def user(a: Article) -> str:
    """The message for one article: date, title and text, cut at [run] chars when that is set; a missing date or title is left out (the gold set has neither).
    The article's ticker is not sent."""
    body = a.body[:RUN.chars] if RUN.chars > 0 else a.body
    head = "\n".join(line for line in (f"Date: {a.date}" if a.date else "", f"Title: {a.title}" if a.title else "") if line)
    return f"{head}\n\n{body}" if head else body


def parse(text: str, task: str) -> BaseModel:
    """The answer to the question `task` ("detail" or "gate"); ValueError (pydantic's ValidationError) when the text is not valid JSON of that shape."""
    t = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return QUESTIONS[task].answer.model_validate_json(t)


def apply(rec: Record, text: str, task: str) -> Record:
    """`rec` with the answer in `text` filled in, or with `error` set when the text is not a valid answer."""
    try:
        return rec.model_copy(update=parse(text, task).model_dump())
    except ValidationError as e:
        return rec.model_copy(update={"error": f"invalid answer: {str(e)[:400]}"})

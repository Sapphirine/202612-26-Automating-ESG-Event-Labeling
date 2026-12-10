"""The LLM step: for each article the student let through, the LLM gives the key issues, the scope, the impact type and a short summary, or says that the article has no ESG content.
The instruction and the 35 key issues are in prompt.toml (a copy of the labeling prompt of the research project; the pipeline does not import it)."""
import random
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Literal

from pydantic import BaseModel, Field, create_model, model_validator
from tqdm import tqdm

from .config import PROMPT, settings
from .models import Article, Labeled

NONE = "none"  # the answer for an article with no ESG matter
TASK = tomllib.loads(PROMPT.read_text(encoding="utf-8"))["task"]
ISSUES = [i for issues in TASK["issues"].values() for i in issues]
KEY_ISSUES = "\n\nThe key issues, by pillar:\n" + "\n".join(f"{p}:\n" + "\n".join(f"- {i}" for i in issues) for p, issues in TASK["issues"].items())
SUMMARY = ('\n\nAlso write "summary": at most two sentences in English that say what happened and whom it concerns, using only what the article says. '
           'When "issues" is ["none"], "summary" is an empty string.')
SYSTEM = TASK["instruction"].format(max_issues=TASK["max_issues"]) + KEY_ISSUES + SUMMARY
ATTEMPTS = 5  # tries per article: the pause before the next one doubles from 2 s (with some jitter), at most 60 s, which also rides out a rate limit


class _Answer(BaseModel):
    @model_validator(mode="after")
    def _consistent(self):
        if len(set(self.issues)) != len(self.issues):
            raise ValueError('"issues" must not repeat an issue')
        if NONE in self.issues and len(self.issues) > 1:
            raise ValueError('"none" must be the only entry of "issues"')
        if len({self.issues == [NONE], self.scope == NONE, self.impact_type == NONE}) > 1:
            raise ValueError('"issues", "scope" and "impact_type" must all be "none", or none of them')
        if (self.issues == [NONE]) != (self.summary == ""):
            raise ValueError('"summary" is empty exactly when "issues" is ["none"]')
        return self


Answer: type[BaseModel] = create_model(
    "Answer", __base__=_Answer, issues=(list[Literal[tuple([*ISSUES, NONE])]], Field(min_length=1, max_length=TASK["max_issues"])),
    scope=(Literal[tuple([*TASK["scopes"], NONE])], ...), impact_type=(Literal[tuple([*TASK["impact_types"], NONE])], ...), summary=(str, ...))


def check_issues(names: set[str]) -> None:
    """The prompt and the database must have the same key issues, or an answer could not be stored."""
    if set(ISSUES) != names:
        raise SystemExit(f"the issues of prompt.toml and of the database differ: only in the prompt {sorted(set(ISSUES) - names)}, only in the database {sorted(names - set(ISSUES))}")


def _user(a: Article) -> str:
    return f"Date: {a.published_at[:10]}\nTitle: {a.title}\n\n{a.body}"


def _ask(client, a: Article) -> BaseModel:
    """The answer for one article; an API error or an invalid answer is tried again, the last failure is raised."""
    from google.genai import types

    config = types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.0, max_output_tokens=settings.gemini_max_tokens, response_mime_type="application/json",
                                         response_json_schema=Answer.model_json_schema(), thinking_config=types.ThinkingConfig(thinking_level=settings.gemini_thinking.upper()))
    for attempt in range(ATTEMPTS):
        try:
            text = client.models.generate_content(model=settings.gemini_model, contents=_user(a), config=config).text or ""
            return Answer.model_validate_json(text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip())
        except Exception:  # an invalid answer and an API error are handled alike
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(min(60.0, 2.0 * 2**attempt) * random.uniform(0.75, 1.25))
    raise AssertionError  # not reached


def label(articles: list[Article], issue_id: dict[str, str]) -> tuple[list[Labeled], int, list[str]]:
    """The articles with ESG content, with their answers; the number of articles the LLM found not to carry ESG content; the ids of the articles with no valid answer."""
    from google import genai

    client = genai.Client(vertexai=True, project=settings.gemini_project, location=settings.gemini_location)

    def one(a: Article):
        try:
            return _ask(client, a)
        except Exception as e:
            tqdm.write(f"  {a.id}: no valid answer after {ATTEMPTS} tries: {type(e).__name__}: {str(e)[:200]}")
            return None

    answers: list = [None] * len(articles)
    with ThreadPoolExecutor(settings.llm_threads) as ex, tqdm(total=len(articles), desc="label", unit="article") as bar:
        futures = {ex.submit(one, a): i for i, a in enumerate(articles)}
        for f in as_completed(futures):
            answers[futures[f]] = f.result()
            bar.update()
    kept, none, failed = [], 0, []
    for a, ans in zip(articles, answers, strict=True):
        if ans is None:
            failed.append(a.id)
        elif ans.issues == [NONE]:
            none += 1
        else:
            kept.append(Labeled(article=a, issues=[issue_id[i] for i in ans.issues], scope=ans.scope, impact_type=ans.impact_type, summary=ans.summary))
    return kept, none, failed

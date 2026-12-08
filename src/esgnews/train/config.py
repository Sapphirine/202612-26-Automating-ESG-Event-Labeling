"""configs/train.toml as validated models."""
from typing import Literal

from pydantic import Field, model_validator

from ..settings import Section, load


class Model(Section):
    repo: str
    max_length: int = Field(ge=8)
    dropout: float = Field(ge=0, lt=1)
    attention: Literal["flash_attention_2", "sdpa"]


class Fit(Section):
    epochs: int = Field(ge=1)
    lr: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    warmup: float = Field(ge=0, lt=1)
    batch: int = Field(ge=1)
    micro_tokens: int = Field(ge=1)
    eval_tokens: int = Field(ge=1)
    seed: int


class Check(Section):
    target_recall: float = Field(gt=0, le=1)


class Config(Section):
    model: Model
    fit: Fit
    check: Check

    @model_validator(mode="after")
    def _fits(self):
        if min(self.fit.micro_tokens, self.fit.eval_tokens) < self.model.max_length:
            raise ValueError("micro_tokens and eval_tokens must be at least max_length, so that one article fits in a pass")
        return self


CFG = load("train", Config)
NAME = f"{CFG.model.repo.rsplit('/', 1)[-1].lower()}-{CFG.model.max_length}"  # the default name of a run: the model and the length

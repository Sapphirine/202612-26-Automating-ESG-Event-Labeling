"""configs/embed.toml as validated models."""
from typing import Literal

from pydantic import Field

from ..settings import Section, load


class Model(Section):
    repo: str
    max_length: int = Field(ge=1)
    dtype: Literal["bfloat16", "float16", "float32"]
    batch_tokens: int = Field(ge=1)


class Service(Section):
    host: str
    port: int = Field(ge=1, le=65535)
    chunk: int = Field(ge=1)


class Config(Section):
    model: Model
    service: Service


CFG = load("embed", Config)

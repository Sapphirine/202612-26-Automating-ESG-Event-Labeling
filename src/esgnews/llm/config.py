"""configs/llm.toml as validated models."""
from pydantic import Field

from ..settings import Section, load


class Model(Section):
    alias: str  # model name in requests
    repo: str  # Hugging Face repository of the GGUF files
    file: str
    extra_args: list[str] = []  # more llama-server arguments


class LlamaCpp(Section):
    tag: str
    build: str


class Server(Section):
    host: str
    port: int = Field(ge=1, le=65535)
    context: int = Field(ge=1)
    parallel: int = Field(ge=1)
    threads: int = Field(ge=1)
    batch: int = Field(ge=1)
    ubatch: int = Field(ge=1)
    cache_type: str


class Request(Section):
    temperature: float = Field(ge=0)
    top_p: float = Field(gt=0, le=1)
    top_k: int = Field(ge=0)
    presence_penalty: float
    max_tokens: int = Field(ge=1)
    timeout: float = Field(gt=0)


class Config(Section):
    model: Model
    llama_cpp: LlamaCpp
    server: Server
    request: Request


CFG = load("llm", Config)
MODEL, SERVER, REQUEST = CFG.model, CFG.server, CFG.request

import tomllib

from ..paths import ROOT

with (ROOT / "configs" / "llm.toml").open("rb") as f:
    CFG = tomllib.load(f)

MODEL, SERVER, REQUEST = CFG["model"], CFG["server"], CFG["request"]

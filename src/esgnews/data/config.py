import tomllib

from ..paths import ROOT

with (ROOT / "configs" / "data.toml").open("rb") as f:
    CFG = tomllib.load(f)

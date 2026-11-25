import tomllib

from ..paths import ROOT

with (ROOT / "configs" / "embed.toml").open("rb") as f:
    CFG = tomllib.load(f)

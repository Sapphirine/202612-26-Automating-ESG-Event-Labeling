"""Base of the settings models: one validated model per configs/*.toml, built when its module is imported."""
import tomllib

from pydantic import BaseModel, ConfigDict

from .paths import ROOT


class Section(BaseModel):
    """A section of a settings file. An unknown key is an error, so a misspelled setting is not silently ignored."""
    model_config = ConfigDict(extra="forbid", frozen=True)


def load[T: BaseModel](name: str, model: type[T]) -> T:
    """configs/<name>.toml as `model`; a missing key or a value out of range stops the program with the pydantic message."""
    with (ROOT / "configs" / f"{name}.toml").open("rb") as f:
        return model.model_validate(tomllib.load(f))

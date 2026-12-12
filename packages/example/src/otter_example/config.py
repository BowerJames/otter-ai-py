"""The package's input contract: the config models and types its factories take.

A factory's parameters are the settings of the component files that use it (its signature is
their schema); a parameter may be typed by a config model from here when its settings are
structured, or shared with another package.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from typing import Literal

from pydantic import Field

from otter_core.config import BaseConfig

__all__ = ["Style"]


class Style(BaseConfig):
    """How a greeter greets."""

    word: str = Field(default="Hello", min_length=1, description="The greeting word.")
    punctuation: Literal["!", "."] = Field(default="!", description="What ends each greeting.")

"""The package's input contract: the base of every toolset component.

A tool package's toolset component subclasses `Toolset`, adding the settings its tools share
(a root folder, a client's settings). Building one binds those settings to the chosen tools.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from typing import Annotated

from pydantic import Field

from otter_core.config import BaseConfig

__all__ = ["Toolset"]


class Toolset(BaseConfig):
    """A toolset component: which of a package's tools to give a model, plus the settings they
    share. Tool packages subclass it; the subclass is the context their tools are bound to."""

    tools: list[Annotated[str, Field(min_length=1)]] | None = Field(
        default=None, description="Which of the package's tools to give the model, by name. Omit for all of them."
    )

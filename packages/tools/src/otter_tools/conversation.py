"""A tool call as a model made it. It sits below events.py and interfaces.py, which build on it.

A call keeps the name the model gave it, whatever it is: a name that matches no tool is answered
with an error, never refused here.
"""

from typing import Literal

from pydantic import Field, JsonValue

from otter_core.config import BaseConfig

__all__ = ["ToolCallBlock"]


class ToolCallBlock(BaseConfig):
    """A tool call the model made."""

    type: Literal["tool_call"]
    id: str = Field(min_length=1, description="The call's id; its result refers to it.")
    name: str = Field(min_length=1, description="The tool called, as the model named it.")
    arguments: dict[str, JsonValue] | str = Field(
        default_factory=dict, description="A mapping, or JSON text exactly as the model produced it."
    )

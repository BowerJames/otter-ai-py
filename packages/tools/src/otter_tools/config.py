"""A tool as a model is offered it. Every protocol package turns it into its own protocol's shape."""

from typing import Annotated

from pydantic import Field, JsonValue, StringConstraints

from otter_core.config import BaseConfig

__all__ = ["Tool", "ToolName"]

ToolName = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
"""A tool definition's name."""


class Tool(BaseConfig):
    """A tool the model may call."""

    name: ToolName = Field(description="Letters, digits, _ and -; at most 64 characters.")
    description: str | None = Field(default=None, min_length=1, description="What it does; guides when to call it.")
    parameters: dict[str, JsonValue] | None = Field(
        default=None, description="JSON Schema for the arguments (an object); omit if it takes none."
    )
    strict: bool | None = Field(default=None, description="Ask the API to make arguments match the schema exactly.")

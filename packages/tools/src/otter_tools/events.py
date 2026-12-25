"""What running a tool call says as it happens. Whoever runs it adds its own event for the result."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

__all__ = ["Hook", "ToolStart"]


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolStart(_Event):
    """A tool call starts running: it wasn't blocked, and it has one of the parallel slots."""

    type: Literal["tool_start"] = "tool_start"
    tool_call_id: str = Field(description="The tool call's id.")
    name: str = Field(description="The tool called.")


class Hook(_Event):
    """A hook point emitted on a hook bus, and what the handlers decided."""

    type: Literal["hook"] = "hook"
    hook: str = Field(description="The hook point, such as before_tool_call or tool_result.")
    payload: dict[str, JsonValue] = Field(description="What the handlers were given.")
    decision: dict[str, JsonValue] | None = Field(description="The handlers' decision; None for no change.")

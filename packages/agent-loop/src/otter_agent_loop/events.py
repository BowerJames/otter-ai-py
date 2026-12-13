"""The package's output contract: what `service.run` yields.

A run yields, for each model turn: a TurnStart, then the model's own model-stream events
unchanged (text, reasoning, tool calls, message, finish), then one ToolResult per tool call, in
the order the model made them. With a hook bus, each ToolResult comes after its call's Hook
events: `before_tool_call`, then `tool_result` (not for a blocked call). It ends with a Transcript (the whole conversation, ready to use
as the next run's `messages`) and a Done, always last.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from otter_model_stream.config import Message as ConversationMessage
from otter_model_stream.events import (
    Finish,
    Message,
    ReasoningDelta,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    Usage,
)

__all__ = ["Done", "Hook", "ToolResult", "Transcript", "TurnStart"]


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TurnStart(_Event):
    """A model turn begins; the model's events for it follow."""

    type: Literal["turn"] = "turn"
    turn: int = Field(ge=1, description="1 for the first turn of the run.")


class ToolResult(_Event):
    """The result of one tool call, as sent back to the model (plus details the model never sees)."""

    type: Literal["tool_result"] = "tool_result"
    id: str = Field(description="The tool call's id.")
    name: str = Field(description="The tool called.")
    output: str = Field(description="What the model sees.")
    is_error: bool = Field(description="The call failed: an error output, an unknown tool, or a timeout.")
    details: dict[str, JsonValue] | None = Field(default=None, description="The tool's details; not sent to the model.")
    duration: float = Field(ge=0, description="Seconds the call took.")


class Hook(_Event):
    """A hook point the loop emitted on its hook bus, and what the handlers decided."""

    type: Literal["hook"] = "hook"
    hook: str = Field(description="The hook point: before_tool_call or tool_result.")
    payload: dict[str, JsonValue] = Field(description="What the handlers were given.")
    decision: dict[str, JsonValue] | None = Field(description="The handlers' decision; None for no change.")


class Transcript(_Event):
    """The whole conversation after the run, in model-stream's input shape."""

    type: Literal["transcript"] = "transcript"
    messages: list[ConversationMessage] = Field(description="Use as the next run's `messages` to continue.")


class Done(_Event):
    """The end of the run. Always the last event."""

    type: Literal["done"] = "done"
    reason: Literal["answered", "max_turns", "aborted"] = Field(
        description=(
            "answered: the model's last turn called no tools; max_turns: the limit was reached; "
            "aborted: the run's abort event was set before a model call."
        )
    )
    turns: int = Field(ge=0, description="Model turns taken; 0 if aborted before the first.")
    usage: Usage | None = Field(default=None, description="Token usage summed over every turn that reported it.")


LoopEvent = Annotated[
    TurnStart | TextDelta | ReasoningDelta | ToolCallDelta | ToolCall | Message | Finish
    | Hook | ToolResult | Transcript | Done,
    Field(discriminator="type"),
]

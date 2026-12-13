"""The package's output contract: what `service.run` yields.

A run yields, for each model turn: a TurnStart, then the model's own model-stream events unchanged
(text_delta, reasoning_delta and tool_call_delta, then assistant_message, which announces the
turn's tool calls and carries its usage), then each tool call's events as they happen. No tool
runs before the turn's assistant_message. A turn's calls run concurrently, so their events
interleave, but each call's own come in order: its `before_tool_call` Hook (with a hook bus), a
ToolStart unless the hook blocked the call, its `tool_result` Hook (with a hook bus, not for a
blocked call), and its ToolMessageEvent. Tool messages therefore arrive in the order the calls
finish, which is also the order they enter the conversation. It ends with a Done, always last, saying why the run ended.
Its turns are the TurnStart events; its usage is the sum of its assistant_message events' usage.

The conversation a run builds is its input, then the `message` of each turn's
`assistant_message` (unless it is None: the turn produced nothing) and of each `tool_message`, in
order.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from otter_model_stream.conversation import ToolMessage
from otter_model_stream.events import (
    AssistantMessageEvent,
    ReasoningDelta,
    TextDelta,
    ToolCallDelta,
)

__all__ = ["Done", "Hook", "ToolMessageEvent", "ToolStart", "TurnStart"]


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TurnStart(_Event):
    """A model turn begins; the model's events for it follow."""

    type: Literal["turn"] = "turn"
    turn: int = Field(ge=1, description="1 for the first turn of the run.")


class ToolStart(_Event):
    """A tool call starts running: it wasn't blocked, and it has one of the turn's parallel slots."""

    type: Literal["tool_start"] = "tool_start"
    tool_call_id: str = Field(description="The tool call's id.")
    name: str = Field(description="The tool called.")


class ToolMessageEvent(_Event):
    """One tool call's result: the tool message added to the conversation, exactly as the model
    gets it, plus what the model never sees."""

    type: Literal["tool_message"] = "tool_message"
    message: ToolMessage = Field(
        description="The tool message added: tool_call_id, content, and is_error (true for an error output, "
        "a blocked call, an unknown tool or a timeout)."
    )
    name: str = Field(description="The tool called.")
    details: dict[str, JsonValue] | None = Field(default=None, description="The tool's details; not sent to the model.")
    duration: float = Field(ge=0, description="Seconds the tool ran, from its ToolStart; 0 for a blocked call.")


class Hook(_Event):
    """A hook point the loop emitted on its hook bus, and what the handlers decided."""

    type: Literal["hook"] = "hook"
    hook: str = Field(description="The hook point: before_tool_call or tool_result.")
    payload: dict[str, JsonValue] = Field(description="What the handlers were given.")
    decision: dict[str, JsonValue] | None = Field(description="The handlers' decision; None for no change.")


class Done(_Event):
    """The end of the run. Always the last event."""

    type: Literal["done"] = "done"
    reason: Literal["answered", "max_turns", "aborted"] = Field(
        description=(
            "answered: the model's last turn called no tools; max_turns: the limit was reached; "
            "aborted: the run's abort event was set before a model call."
        )
    )


LoopEvent = Annotated[
    TurnStart | TextDelta | ReasoningDelta | ToolCallDelta | AssistantMessageEvent
    | Hook | ToolStart | ToolMessageEvent | Done,
    Field(discriminator="type"),
]

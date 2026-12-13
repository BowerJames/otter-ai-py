"""The package's output contract: what `service.run` yields.

A run yields, for each model turn: a TurnStart, then the model's own model-stream events
unchanged (text_delta, reasoning_delta, tool_call_delta, tool_call, assistant_message, finish),
then one ToolMessageEvent per tool call, in the order the model made them. With a hook bus, each
ToolMessageEvent comes after its call's Hook events: `before_tool_call`, then `tool_result` (not
for a blocked call). It ends with a Done, always last.

The conversation a run builds is its input, then the `message` of each turn's
`assistant_message` (unless its content is empty) and of each `tool_message`, in order.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from otter_model_stream.config import ToolMessage
from otter_model_stream.events import (
    AssistantMessageEvent,
    Finish,
    ReasoningDelta,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    Usage,
)

__all__ = ["Done", "Hook", "ToolMessageEvent", "TurnStart"]


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TurnStart(_Event):
    """A model turn begins; the model's events for it follow."""

    type: Literal["turn"] = "turn"
    turn: int = Field(ge=1, description="1 for the first turn of the run.")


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
    duration: float = Field(ge=0, description="Seconds the call took.")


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
    turns: int = Field(ge=0, description="Model turns taken; 0 if aborted before the first.")
    usage: Usage | None = Field(default=None, description="Token usage summed over every turn that reported it.")


LoopEvent = Annotated[
    TurnStart | TextDelta | ReasoningDelta | ToolCallDelta | ToolCall | AssistantMessageEvent | Finish
    | Hook | ToolMessageEvent | Done,
    Field(discriminator="type"),
]

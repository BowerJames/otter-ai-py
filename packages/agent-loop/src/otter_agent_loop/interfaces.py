"""The agent loop's view of what it is given: a Model to stream turns, tool definitions to offer
it, and a ToolExecutor to run the calls it makes.

These belong to the loop, not to whoever provides models and tools. A model provider needs
nothing from here: anything callable with these arguments is a Model, such as an async
generator function, a callable object (a protocol package's model, e.g. `chat_completions_model(...)`)
or a partial. The loop only calls it, so a model needs no object around it.

The definitions the model is offered and the executor that runs its calls are separate: the loop
knows nothing about how they are coupled. Every call the model makes goes to the executor, whole
(id, name and arguments as sent), including calls to a tool that was never offered or with
arguments that don't parse: what those become is the executor's choice. Expected failures are a
ToolOutput with `is_error=True`; an exception means a bug, and stops the run.

A HookBus, if given, is where the loop emits its hook points (otter-hooks' `hook_bus` is one).
The loop names them and decides what their payloads hold and which decisions it accepts:

- `before_tool_call`, before each tool call, with `id`, `name` and `arguments` (JSON text the
  model sent is parsed; text that isn't valid JSON stays a string). A BlockToolCall decision with
  `block: true` skips the tool: the model gets `reason` as an error output. None carries on.
- `tool_result`, after each call that wasn't blocked (a timeout included),
  with `id`, `name` and the ToolOutput's fields. A ToolOutput decision replaces the result
  whole; None keeps it.
"""

from collections.abc import AsyncGenerator, Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from otter_model_stream.conversation import AssistantMessage, ToolCallBlock, ToolMessage, UserMessage
from otter_model_stream.config import Tool as ToolDefinition
from otter_model_stream.events import StreamEvent

__all__ = [
    "BEFORE_TOOL_CALL",
    "TOOL_RESULT",
    "BlockToolCall",
    "ConversationMessage",
    "HookBus",
    "Model",
    "ToolCallBlock",
    "ToolDefinition",
    "ToolExecutor",
    "ToolOutput",
]

BEFORE_TOOL_CALL = "before_tool_call"
"""The hook emitted before each tool call; it may block the call."""

TOOL_RESULT = "tool_result"
"""The hook emitted after each tool call that wasn't blocked; it may replace the result."""

ConversationMessage = UserMessage | AssistantMessage | ToolMessage
"""A message of model-stream's neutral conversation."""


class Model(Protocol):
    """Streams one turn of a conversation as model-stream's neutral events, when called."""

    def __call__(
        self,
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition] = (),
    ) -> AsyncGenerator[StreamEvent]: ...


class ToolOutput(BaseModel):
    """What a tool call produced. `output` and `is_error` go to the model; `details` never do."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    output: str = Field(description="The result the model sees, as text.")
    is_error: bool = Field(default=False, description="The call failed; `output` says why.")
    details: dict[str, JsonValue] | None = Field(
        default=None, description="Anything else worth keeping (paths, exit codes, diffs); never sent to the model."
    )


class ToolExecutor(Protocol):
    """Runs a tool call the model made, whatever its name: the loop sends every call here.

    The call arrives whole: its id, its name as the model wrote it, and its arguments exactly as
    sent (a mapping, or JSON text). Expected failures, an unknown name or bad arguments included,
    are a ToolOutput with `is_error=True`; an exception means a bug, and stops the run.
    """

    async def __call__(self, call: ToolCallBlock, /) -> ToolOutput: ...


class BlockToolCall(BaseModel):
    """A `before_tool_call` decision: `block: true` skips the tool, and the model gets `reason` as
    an error output instead."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    block: bool = Field(description="Skip the tool call.")
    reason: str | None = Field(default=None, min_length=1, description="What the model is told; needed to block.")

    @model_validator(mode="after")
    def _reason_to_block(self) -> "BlockToolCall":
        if self.block and self.reason is None:
            raise ValueError("a decision that blocks needs a reason")
        return self


class HookBus(Protocol):
    """Where the loop emits its hook points: handlers' decision, or None for no change."""

    async def emit(self, hook: str, payload: dict[str, JsonValue]) -> dict[str, JsonValue] | None: ...

"""The agent loop's view of what it is given: a Model to stream turns, and Tools to call.

These belong to the loop, not to whoever provides models and tools. A model provider needs
nothing from here: anything callable with these arguments is a Model, such as an async
generator function, a bound method (model-stream's `build_model(config).stream`) or a partial.
The loop only calls it, so a model needs no object around it. A tool provider builds its tools
however it likes, as closures over its own context, settings or clients, and only has to present
them like this: a definition the model sees, and a call on the model's arguments that returns a
ToolOutput.

Every pydantic model in __all__ has a JSON Schema snapshot in schemas/. After changing one,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from collections.abc import AsyncGenerator, Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from otter_model_stream.config import AssistantMessage, ToolMessage, UserMessage
from otter_model_stream.config import Tool as ToolDefinition
from otter_model_stream.events import StreamEvent

__all__ = ["ConversationMessage", "Model", "Tool", "ToolDefinition", "ToolOutput"]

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


class Tool(Protocol):
    """A tool, as the loop uses it: a definition for the model, and a call on the model's arguments.

    `arguments` arrive exactly as the model sent them: a mapping, or JSON text. Checking them is
    the tool's job. Expected failures, bad arguments included, are a ToolOutput with
    `is_error=True`; an exception means a bug, and stops the run.
    """

    @property
    def definition(self) -> ToolDefinition: ...

    async def __call__(self, arguments: dict[str, JsonValue] | str) -> ToolOutput: ...

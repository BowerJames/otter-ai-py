"""The agent loop's view of what it is given: a Model to stream turns, tool definitions to offer
it, and a ToolExecutor to run the calls it makes.

These belong to the loop, not to whoever provides models and tools. A model provider needs
nothing from here: anything callable with these arguments is a Model, such as an async
generator function, a callable object (a protocol package's model, e.g. `chat_completions_model(...)`)
or a partial. The loop only calls it, so a model needs no object around it.

Tools are otter-tools': the definitions the model is offered, the ToolExecutor every call goes to,
and the HookBus its two hook points (`before_tool_call`, `tool_result`) are emitted on. An executor
or handler that raises stops the run.
"""

from collections.abc import AsyncGenerator, Sequence
from typing import Protocol

from otter_model_stream.conversation import AssistantMessage, ToolMessage, UserMessage
from otter_model_stream.events import StreamEvent
from otter_tools.config import Tool as ToolDefinition

__all__ = ["ConversationMessage", "Model"]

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

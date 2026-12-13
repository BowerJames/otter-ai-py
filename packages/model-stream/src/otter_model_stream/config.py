"""The package's input contract: the neutral conversation (conversation.py) and the tools every
protocol accepts.

A neutral streamer converts them into its protocol package's own shapes, and that package checks
the result.
"""

from typing import Annotated

from pydantic import Field, JsonValue, StringConstraints

from otter_core.config import BaseConfig
from otter_model_stream.conversation import AssistantMessage, ToolMessage, UserMessage

__all__ = ["Tool", "ToolName", "check_conversation"]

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


def check_conversation(messages: list[UserMessage | AssistantMessage | ToolMessage], tools: list[Tool]) -> None:
    """Rules every protocol shares: unique tool names and call ids, and each tool call answered
    by tool messages straight after its assistant message (unless that message is the last)."""
    names = [tool.name for tool in tools]
    if duplicates := sorted({name for name in names if names.count(name) > 1}):
        raise ValueError(f"tool names must be unique; repeated: {', '.join(duplicates)}")
    seen: set[str] = set()
    pending: list[str] = []
    for position, message in enumerate(messages):
        where = f"messages[{position}]"
        if isinstance(message, ToolMessage):
            if message.tool_call_id not in pending:
                raise ValueError(
                    f"{where}: tool_call_id {message.tool_call_id!r} does not answer a tool call in the assistant "
                    "message just before it"
                )
            pending.remove(message.tool_call_id)
            continue
        if pending:
            raise ValueError(f"{where}: no tool message for tool call {', '.join(map(repr, pending))}")
        if isinstance(message, AssistantMessage):
            for call in message.tool_calls():
                if call.id in seen:
                    raise ValueError(f"{where}: tool call id {call.id!r} is used twice")
                seen.add(call.id)
                pending.append(call.id)


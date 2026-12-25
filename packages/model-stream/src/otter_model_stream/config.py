"""The rules a conversation given to a model keeps, whatever its protocol. The tools it is offered
with are otter-tools' `Tool`s."""

from otter_model_stream.conversation import AssistantMessage, ToolMessage, UserMessage
from otter_tools.config import Tool

__all__ = ["check_conversation"]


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


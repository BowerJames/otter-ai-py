"""How the standard conversion reads a streamed event: only the fields the Messages standard
defines and the conversion uses.

The stream itself is JSON, exactly as the provider sent it; these models read it. Anything else in
an event is allowed and left alone. A field the standard lets a provider leave out is optional; one
that is present but breaks the standard fails validation, at that field. Event, block and delta
types the conversion doesn't know are told apart by their `type` before any of these is used.
"""

from pydantic import BaseModel, ConfigDict, JsonValue

__all__ = [
    "BlockDelta",
    "BlockStart",
    "EventUsage",
    "InputJsonDelta",
    "MessageDelta",
    "MessageStart",
    "RedactedThinkingStart",
    "SignatureDelta",
    "TextDelta",
    "TextStart",
    "ThinkingDelta",
    "ThinkingStart",
    "ToolUseStart",
]


class _Read(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)


class EventUsage(_Read):
    """Usage as message_start gives it, or as message_delta updates it: any field may be left out."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None


class _StartedMessage(_Read):
    usage: EventUsage | None = None


class MessageStart(_Read):
    message: _StartedMessage = _StartedMessage()


class _Stop(_Read):
    stop_reason: str | None = None


class MessageDelta(_Read):
    delta: _Stop = _Stop()
    usage: EventUsage | None = None


class BlockStart(_Read):
    index: int
    content_block: dict[str, JsonValue]


class TextStart(_Read):
    text: str = ""


class ThinkingStart(_Read):
    thinking: str = ""
    signature: str | None = None


class RedactedThinkingStart(_Read):
    data: str


class ToolUseStart(_Read):
    id: str
    name: str


class BlockDelta(_Read):
    index: int
    delta: dict[str, JsonValue]


class TextDelta(_Read):
    text: str


class ThinkingDelta(_Read):
    thinking: str


class SignatureDelta(_Read):
    signature: str


class InputJsonDelta(_Read):
    partial_json: str

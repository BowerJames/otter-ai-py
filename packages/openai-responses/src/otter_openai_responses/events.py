"""How the standard conversion reads a streamed event: only the fields the Responses standard
defines and the conversion uses.

The stream itself is JSON, exactly as the API sent it; these models read it. Anything else in an
event is allowed and left alone. A field the standard lets the API leave out is optional; one that
is present but breaks the standard fails validation, at that field. Event and item types the
conversion doesn't know are told apart by their `type` before any of these is used.
"""

from pydantic import BaseModel, ConfigDict, JsonValue

__all__ = [
    "Delta",
    "ErrorEvent",
    "FunctionCallItem",
    "ItemEvent",
    "MessageItem",
    "ReasoningItem",
    "ResponseEvent",
    "ResponseUsage",
]


class _Read(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)


class ItemEvent(_Read):
    """response.output_item.added and .done: an output item, at its place in the turn."""

    output_index: int
    item: dict[str, JsonValue]


class Delta(_Read):
    """A text, reasoning or arguments delta, for the item at `output_index`."""

    output_index: int
    delta: str
    summary_index: int | None = None


class _Text(_Read):
    type: str
    text: str | None = None


class MessageItem(_Read):
    content: list[_Text] = []


class ReasoningItem(_Read):
    id: str
    summary: list[_Text] = []
    content: list[_Text] | None = None
    encrypted_content: str | None = None


class FunctionCallItem(_Read):
    call_id: str
    name: str
    arguments: str = ""


class _InputDetails(_Read):
    cached_tokens: int | None = None
    cache_write_tokens: int | None = None


class _OutputDetails(_Read):
    reasoning_tokens: int | None = None


class ResponseUsage(_Read):
    input_tokens: int
    output_tokens: int
    input_tokens_details: _InputDetails | None = None
    output_tokens_details: _OutputDetails | None = None


class _IncompleteDetails(_Read):
    reason: str | None = None


class _Failure(_Read):
    code: str | None = None
    message: str | None = None


class _Response(_Read):
    status: str | None = None
    incomplete_details: _IncompleteDetails | None = None
    usage: ResponseUsage | None = None
    error: _Failure | None = None


class ResponseEvent(_Read):
    """response.completed, .incomplete and .failed: the turn's end."""

    response: _Response


class ErrorEvent(_Read):
    code: str | None = None
    message: str = "the API sent an error"

"""The package's output contract: the events `service.stream` yields.

A stream yields, in order of arrival, any number of TextDelta, ReasoningDelta and ToolCallDelta
events; then one ToolCall per complete function call, in the order the model made them; then one
Message holding the whole turn; then exactly one Finish. Each event serializes to one line of JSON
with `event.model_dump_json()`.

Message.output is the turn's output items in order, each one an input item of the conversation
(config.py) to come: text a Message from the assistant, reasoning a Reasoning, a function call a
FunctionCall. Continuing a conversation is appending them, then a FunctionCallOutput per call.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "Finish",
    "Message",
    "ReasoningDelta",
    "ReplyFunctionCall",
    "ReplyReasoning",
    "ReplyText",
    "TextDelta",
    "ToolCall",
    "ToolCallDelta",
    "Usage",
]


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TextDelta(_Event):
    """The next piece of the answer text."""

    type: Literal["text"] = "text"
    text: str = Field(min_length=1)


class ReasoningDelta(_Event):
    """The next piece of the reasoning's summary (or of its text, where the API gives it)."""

    type: Literal["reasoning"] = "reasoning"
    text: str = Field(min_length=1)


class ToolCallDelta(_Event):
    """A fragment of a function call as it streams in. Fragments with the same index form one call:
    the first carries its id and name, later ones more of the arguments' JSON text."""

    type: Literal["tool_call_delta"] = "tool_call_delta"
    index: int = Field(ge=0, description="Which function call in this turn the fragment belongs to.")
    id: str | None = Field(default=None, description="The call's id (call_id), if this fragment carries it.")
    name: str | None = Field(default=None, description="The function name, if this fragment carries it.")
    arguments: str = Field(default="", description="The next piece of the arguments' JSON text.")


class ToolCall(_Event):
    """A complete function call. Run it and send the result back."""

    type: Literal["tool_call"] = "tool_call"
    index: int = Field(ge=0, description="Position of the call among this turn's calls.")
    id: str = Field(description="The call's id (call_id); send the result back with it.")
    name: str = Field(description="The function to call.")
    arguments: str = Field(description="The arguments exactly as the model produced them: JSON text, usually valid.")


class ReplyText(_Event):
    """Text the model wrote: one output message's text."""

    type: Literal["text"] = "text"
    text: str


class ReplyReasoning(_Event):
    """A reasoning item. Send it back as it is: the API carries the reasoning on from its id and
    encrypted content."""

    type: Literal["reasoning"] = "reasoning"
    id: str
    summary: list[str] = Field(default_factory=list, description="The summary's parts, if one was asked for.")
    text: list[str] = Field(default_factory=list, description="The reasoning's own text, where the API gives it.")
    encrypted_content: str | None = Field(default=None, description="The reasoning, encrypted by the API.")


class ReplyFunctionCall(_Event):
    """A function call, as it goes back into the conversation."""

    type: Literal["function_call"] = "function_call"
    call_id: str
    name: str
    arguments: str = Field(description="JSON text, exactly as the model produced it.")


ReplyItem = Annotated[ReplyText | ReplyReasoning | ReplyFunctionCall, Field(discriminator="type")]


class Message(_Event):
    """The whole turn: its output items in order. Items of kinds the package doesn't handle (the
    API's own tools) are left out."""

    type: Literal["message"] = "message"
    output: list[ReplyItem]


class Usage(_Event):
    """Token counts reported by the API. `input_tokens` includes the cached ones: those read from
    the cache (`cached_tokens`) and those written to it (`cache_write_tokens`)."""

    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None


class Finish(_Event):
    """The end of the stream. Always the last event."""

    type: Literal["finish"] = "finish"
    status: str | None = Field(description="The response's status: completed or incomplete; None if not reported.")
    incomplete_reason: str | None = Field(
        default=None, description="Why an incomplete response stopped, e.g. max_output_tokens or content_filter."
    )
    usage: Usage | None = Field(default=None, description="Token usage, if the API reported it.")


StreamEvent = Annotated[
    TextDelta | ReasoningDelta | ToolCallDelta | ToolCall | Message | Finish, Field(discriminator="type")
]

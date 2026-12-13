"""The package's output contract: the neutral events `service.stream` yields, whatever the protocol.

A stream yields, in order of arrival, any number of TextDelta, ReasoningDelta and ToolCallDelta
events; then one ToolCall per complete tool call; then one AssistantMessageEvent holding the whole
turn; then exactly one Finish. Each event serializes to one line of JSON with
`event.model_dump_json()`; its `type` names it (`text_delta`, `reasoning_delta`, `tool_call_delta`,
`tool_call`, `assistant_message`, `finish`).

AssistantMessageEvent.message has the shape of an assistant message in a stream config, so
continuing a conversation is: append it to `messages`, then add a tool message per tool call.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

__all__ = [
    "AssistantMessageEvent",
    "Finish",
    "ReasoningDelta",
    "ReplyMessage",
    "ReplyReasoning",
    "ReplyText",
    "ReplyToolCall",
    "TextDelta",
    "ToolCall",
    "ToolCallDelta",
    "Usage",
]

FinishReason = Literal["stop", "tool_calls", "length", "refusal", "other"]


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TextDelta(_Event):
    """The next piece of the answer text."""

    type: Literal["text_delta"] = "text_delta"
    text: str = Field(min_length=1)


class ReasoningDelta(_Event):
    """The next piece of the model's reasoning."""

    type: Literal["reasoning_delta"] = "reasoning_delta"
    text: str = Field(min_length=1)


class ToolCallDelta(_Event):
    """A fragment of a tool call as it streams in. Fragments with the same index form one call;
    the first carries the id and name, later ones more of the arguments' JSON text."""

    type: Literal["tool_call_delta"] = "tool_call_delta"
    index: int = Field(ge=0, description="Groups the fragments of one call within this turn.")
    id: str | None = Field(default=None, description="The call's id, if this fragment carries it.")
    name: str | None = Field(default=None, description="The tool's name, if this fragment carries it.")
    arguments: str = Field(default="", description="The next piece of the arguments' JSON text.")


class ToolCall(_Event):
    """A complete tool call. Run it and send the result back in a tool message."""

    type: Literal["tool_call"] = "tool_call"
    id: str = Field(description="The call's id; send the result back with this tool_call_id.")
    name: str = Field(description="The tool to call.")
    arguments: dict[str, JsonValue] | str = Field(
        description="A mapping (anthropic-messages), or JSON text exactly as the model produced it (chat-completions)."
    )


class ReplyText(_Event):
    type: Literal["text"] = "text"
    text: str


class ReplyReasoning(_Event):
    type: Literal["reasoning"] = "reasoning"
    text: str = ""
    protocol: str
    signature: str | None = None
    encrypted: str | None = None


class ReplyToolCall(_Event):
    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: dict[str, JsonValue] | str


ReplyBlock = Annotated[ReplyText | ReplyReasoning | ReplyToolCall, Field(discriminator="type")]


class ReplyMessage(_Event):
    """The model's turn, in the shape of an assistant message in a stream config."""

    role: Literal["assistant"] = "assistant"
    content: list[ReplyBlock]


class AssistantMessageEvent(_Event):
    """The whole turn, as the assistant message it adds to the conversation. Copy `message` into
    the next config to continue the conversation."""

    type: Literal["assistant_message"] = "assistant_message"
    message: ReplyMessage


class Usage(_Event):
    """Token counts. `input_tokens` is the whole prompt, cached parts included, in every protocol."""

    input_tokens: int = Field(description="The whole prompt, including tokens read from or written to a cache.")
    output_tokens: int = Field(description="Tokens generated, reasoning included.")
    cache_read_tokens: int | None = Field(default=None, description="Prompt tokens served from a cache.")
    cache_write_tokens: int | None = Field(default=None, description="Prompt tokens written to a cache.")
    reasoning_tokens: int | None = Field(default=None, description="Generated tokens spent reasoning, if reported.")


class Finish(_Event):
    """The end of the stream. Always the last event."""

    type: Literal["finish"] = "finish"
    reason: FinishReason = Field(description="Why generation stopped, the same for every protocol.")
    provider_reason: str | None = Field(description="The protocol's own value, e.g. end_turn or tool_use.")
    usage: Usage | None = Field(default=None, description="Token usage, if the API reported it.")


StreamEvent = Annotated[
    TextDelta | ReasoningDelta | ToolCallDelta | ToolCall | AssistantMessageEvent | Finish, Field(discriminator="type")
]

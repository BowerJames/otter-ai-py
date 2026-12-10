"""The package's output contract: the events `service.stream` yields.

A stream yields, in order of arrival, any number of TextDelta, ThinkingDelta and ToolUseDelta
events; then one ToolUse per complete tool call, in block order; then one Message holding the
whole turn; then exactly one Finish. Each event serializes to one line of JSON with
`event.model_dump_json()`.

Message.message has the shape of an assistant message in a stream config, thinking signatures
included, so continuing a conversation is: append it to `request.messages`, then add a user
message with a tool_result block per tool call.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

__all__ = [
    "Finish",
    "Message",
    "ReplyMessage",
    "ReplyRedactedThinking",
    "ReplyText",
    "ReplyThinking",
    "ReplyToolUse",
    "TextDelta",
    "ThinkingDelta",
    "ToolUse",
    "ToolUseDelta",
    "Usage",
]


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TextDelta(_Event):
    """The next piece of a text block."""

    type: Literal["text"] = "text"
    index: int = Field(ge=0, description="Which content block of the turn it belongs to.")
    text: str = Field(min_length=1)


class ThinkingDelta(_Event):
    """The next piece of the model's reasoning."""

    type: Literal["thinking"] = "thinking"
    index: int = Field(ge=0, description="Which content block of the turn it belongs to.")
    text: str = Field(min_length=1)


class ToolUseDelta(_Event):
    """A fragment of a tool call as it streams in. The first fragment of a block carries the
    call's id and name; later ones carry more of its input as JSON text."""

    type: Literal["tool_use_delta"] = "tool_use_delta"
    index: int = Field(ge=0, description="Which content block of the turn it belongs to.")
    id: str | None = Field(default=None, description="The call's id, on the block's first fragment.")
    name: str | None = Field(default=None, description="The tool's name, on the block's first fragment.")
    partial_json: str = Field(default="", description="The next piece of the input's JSON text.")


class ToolUse(_Event):
    """A complete tool call. Run it and send the result back in a tool_result block."""

    type: Literal["tool_use"] = "tool_use"
    index: int = Field(ge=0, description="Position of the block in this turn.")
    id: str = Field(description="The call's id; send the result back with this tool_use_id.")
    name: str = Field(description="The tool to call.")
    input: dict[str, JsonValue] = Field(description="The call's arguments.")


class ReplyText(_Event):
    type: Literal["text"] = "text"
    text: str


class ReplyThinking(_Event):
    type: Literal["thinking"] = "thinking"
    thinking: str
    signature: str


class ReplyRedactedThinking(_Event):
    type: Literal["redacted_thinking"] = "redacted_thinking"
    data: str


class ReplyToolUse(_Event):
    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    input: dict[str, JsonValue]


ReplyBlock = Annotated[ReplyText | ReplyThinking | ReplyRedactedThinking | ReplyToolUse, Field(discriminator="type")]


class ReplyMessage(_Event):
    """The model's turn, in the shape of an assistant message in a stream config (without
    cache_control: breakpoints are a choice for each request, not part of the reply)."""

    role: Literal["assistant"] = "assistant"
    content: list[ReplyBlock]


class Message(_Event):
    """The whole turn. Copy `message` into the next config to continue the conversation."""

    type: Literal["message"] = "message"
    message: ReplyMessage


class Usage(_Event):
    """Token counts reported by the API. The prompt's size is input + cache write + cache read."""

    input_tokens: int = Field(description="Prompt tokens charged at full price (after the last cache hit).")
    output_tokens: int
    cache_creation_input_tokens: int | None = Field(default=None, description="Prompt tokens written to the cache.")
    cache_read_input_tokens: int | None = Field(default=None, description="Prompt tokens served from the cache.")
    cache_creation_5m_input_tokens: int | None = Field(default=None, description="Cache writes with a 5m TTL.")
    cache_creation_1h_input_tokens: int | None = Field(default=None, description="Cache writes with a 1h TTL.")


class Finish(_Event):
    """The end of the stream. Always the last event."""

    type: Literal["finish"] = "finish"
    reason: str | None = Field(
        description="Why generation stopped: end_turn, tool_use, max_tokens, stop_sequence, pause_turn or refusal."
    )
    usage: Usage | None = Field(default=None, description="Token usage, if the API reported it.")


StreamEvent = Annotated[
    TextDelta | ThinkingDelta | ToolUseDelta | ToolUse | Message | Finish, Field(discriminator="type")
]

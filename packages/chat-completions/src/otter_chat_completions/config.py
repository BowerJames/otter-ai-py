"""The package's input shapes: the conversation, the tools and the request settings.

Field names follow the openai SDK: RequestSettings holds the arguments to
`client.chat.completions.create(..., stream=True)` other than the conversation and the tools.
Only the SDK parameters listed here are supported; anything provider-specific goes in
`extra_body`. Ranges are the SDK's own; a provider may accept less and will reject what it doesn't.
"""

from typing import Annotated, Literal

from pydantic import Field, JsonValue

from otter_core.config import BaseConfig

__all__ = [
    "AssistantMessage",
    "DeveloperMessage",
    "FunctionCall",
    "FunctionDefinition",
    "MessageToolCall",
    "RequestSettings",
    "StreamOptions",
    "SystemMessage",
    "Tool",
    "ToolMessage",
    "UserMessage",
]


# --- Messages ------------------------------------------------------------------------------


class SystemMessage(BaseConfig):
    """Instructions for the model."""

    role: Literal["system"]
    content: str = Field(description="The message text.")


class DeveloperMessage(BaseConfig):
    """Instructions for the model; newer name for a system message on some APIs."""

    role: Literal["developer"]
    content: str = Field(description="The message text.")


class UserMessage(BaseConfig):
    """A message from the user."""

    role: Literal["user"]
    content: str = Field(description="The message text.")


class FunctionCall(BaseConfig):
    """The function a tool call invokes, and its arguments."""

    name: str = Field(description="Name of the function called.")
    arguments: dict[str, JsonValue] | str = Field(
        default_factory=dict,
        description=(
            "The call's arguments: a mapping, sent as JSON text; or JSON text exactly as the model "
            "produced it, sent unchanged."
        ),
    )


class MessageToolCall(BaseConfig):
    """One tool call the model made in an earlier assistant turn."""

    id: str = Field(description="The call's id; the matching tool message refers to it.")
    type: Literal["function"] = "function"
    function: FunctionCall


class AssistantMessage(BaseConfig):
    """An earlier model turn: text, tool calls, or both, and optionally the reasoning behind them."""

    role: Literal["assistant"]
    reasoning_content: str | None = Field(
        default=None,
        description=(
            "The turn's reasoning, for providers that take it back (e.g. Z.ai). Send it complete and "
            "unmodified, as the turn's `message` event gave it."
        ),
    )
    content: str | None = Field(default=None, description="The message text, if any.")
    tool_calls: list[MessageToolCall] | None = Field(default=None, description="Tool calls the model made in this turn.")


class ToolMessage(BaseConfig):
    """The result of one tool call, sent back to the model."""

    role: Literal["tool"]
    tool_call_id: str = Field(description="Id of the tool call this answers.")
    content: str = Field(description="The tool's result, as text (often JSON).")


Message = Annotated[
    SystemMessage | DeveloperMessage | UserMessage | AssistantMessage | ToolMessage,
    Field(discriminator="role"),
]


# --- Tools ---------------------------------------------------------------------------------


class FunctionDefinition(BaseConfig):
    """A function the model may call."""

    name: str = Field(description="The function's name, as the model will call it.")
    description: str | None = Field(
        default=None, description="What the function does; the model uses it to decide when to call."
    )
    parameters: dict[str, JsonValue] | None = Field(
        default=None, description="JSON Schema for the arguments; omit if the function takes none."
    )
    strict: bool | None = Field(default=None, description="Ask the API to make arguments match the schema exactly.")


class Tool(BaseConfig):
    """A tool the model may use. Only function tools are supported."""

    type: Literal["function"] = "function"
    function: FunctionDefinition


# --- Request -------------------------------------------------------------------------------


class StreamOptions(BaseConfig):
    """The SDK's `stream_options`."""

    include_usage: bool = Field(description="Ask the API to report token usage at the end of the stream.")


class RequestSettings(BaseConfig):
    """How to ask: every argument to `chat.completions.create(...)` except the conversation and
    the tools. Unset fields are not sent."""

    model: str = Field(min_length=1, description="The provider's model identifier.")
    tool_choice: Literal["none", "auto", "required"] | None = Field(
        default=None, description="Whether the model may (auto), must (required) or must not (none) call tools."
    )
    parallel_tool_calls: bool | None = Field(
        default=None, description="Whether the model may make several tool calls in one turn."
    )
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = Field(
        default=None, description="How much the model should think; providers support different subsets."
    )
    temperature: float | None = Field(default=None, ge=0, le=2, description="Sampling temperature.")
    top_p: float | None = Field(default=None, ge=0, le=1, description="Nucleus sampling probability mass.")
    max_tokens: int | None = Field(default=None, ge=1, description="Cap on generated tokens (older parameter).")
    max_completion_tokens: int | None = Field(
        default=None, ge=1, description="Cap on generated tokens (newer parameter; providers vary)."
    )
    stop: list[str] | None = Field(
        default=None, min_length=1, max_length=4, description="Sequences that end generation."
    )
    seed: int | None = Field(default=None, description="Seed for best-effort deterministic sampling.")
    stream_options: StreamOptions | None = Field(default=None, description="Streaming options.")
    extra_body: dict[str, JsonValue] = Field(
        default_factory=dict, description="Provider-specific fields, merged into the request body as-is."
    )


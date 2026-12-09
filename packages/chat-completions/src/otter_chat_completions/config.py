"""The package's input contract: what a stream config may contain.

Field names follow the openai SDK. `client` holds the arguments to `AsyncOpenAI(...)` and
`request` the arguments to `client.chat.completions.create(..., stream=True)`. Only the SDK
parameters listed here are supported; anything provider-specific goes in `extra_body`.
Ranges are the SDK's own; a provider may accept less and will reject what it doesn't.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, HttpUrl, JsonValue, StringConstraints, model_validator

from otter_core.config import BaseConfig, EnvSecret

__all__ = [
    "AssistantMessage",
    "ClientConfig",
    "DeveloperMessage",
    "FunctionCall",
    "FunctionDefinition",
    "MessageToolCall",
    "RequestConfig",
    "StreamConfig",
    "StreamOptions",
    "SystemMessage",
    "Tool",
    "ToolMessage",
    "UserMessage",
]

ToolName = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]


class ClientConfig(BaseConfig):
    """How to reach the API: the arguments to `AsyncOpenAI(...)`."""

    base_url: HttpUrl = Field(description="Base URL of the OpenAI-compatible API.")
    api_key: EnvSecret = Field(description="API key, as an environment variable reference like ${ZAI_API_KEY}.")
    timeout: float = Field(default=60, gt=0, description="Request timeout in seconds.")
    max_retries: int = Field(default=2, ge=0, description="Retries on connection errors, 429 and 5xx.")


# --- Messages ------------------------------------------------------------------------------


class SystemMessage(BaseConfig):
    """Instructions for the model."""

    role: Literal["system"]
    content: str = Field(min_length=1, description="The message text.")


class DeveloperMessage(BaseConfig):
    """Instructions for the model; newer name for a system message on some APIs."""

    role: Literal["developer"]
    content: str = Field(min_length=1, description="The message text.")


class UserMessage(BaseConfig):
    """A message from the user."""

    role: Literal["user"]
    content: str = Field(min_length=1, description="The message text.")


class FunctionCall(BaseConfig):
    """The function a tool call invokes, and its arguments."""

    name: ToolName = Field(description="Name of the function called.")
    arguments: dict[str, JsonValue] | str = Field(
        default_factory=dict,
        description=(
            "The call's arguments: a mapping, sent as JSON text; or JSON text exactly as the model "
            "produced it, sent unchanged."
        ),
    )


class MessageToolCall(BaseConfig):
    """One tool call the model made in an earlier assistant turn."""

    id: str = Field(min_length=1, description="The call's id; the matching tool message refers to it.")
    type: Literal["function"] = "function"
    function: FunctionCall


class AssistantMessage(BaseConfig):
    """An earlier model turn: text, tool calls, or both, and optionally the reasoning behind them."""

    role: Literal["assistant"]
    reasoning_content: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "The turn's reasoning, for providers that take it back (e.g. Z.ai). Send it complete and "
            "unmodified, as the turn's `message` event gave it."
        ),
    )
    content: str | None = Field(default=None, min_length=1, description="The message text, if any.")
    tool_calls: list[MessageToolCall] | None = Field(
        default=None, min_length=1, description="Tool calls the model made in this turn."
    )

    @model_validator(mode="after")
    def _has_content_or_tool_calls(self) -> Self:
        if self.content is None and self.tool_calls is None:
            raise ValueError("an assistant message needs content, tool_calls, or both")
        return self


class ToolMessage(BaseConfig):
    """The result of one tool call, sent back to the model."""

    role: Literal["tool"]
    tool_call_id: str = Field(min_length=1, description="Id of the tool call this answers.")
    content: str = Field(description="The tool's result, as text (often JSON).")


Message = Annotated[
    SystemMessage | DeveloperMessage | UserMessage | AssistantMessage | ToolMessage,
    Field(discriminator="role"),
]


# --- Tools ---------------------------------------------------------------------------------


class FunctionDefinition(BaseConfig):
    """A function the model may call."""

    name: ToolName = Field(description="Letters, digits, _ and -; at most 64 characters.")
    description: str | None = Field(
        default=None, min_length=1, description="What the function does; the model uses it to decide when to call."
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


class RequestConfig(BaseConfig):
    """What to ask for: the arguments to `chat.completions.create(...)`. Unset fields are not sent."""

    model: str = Field(min_length=1, description="The provider's model identifier.")
    messages: list[Message] = Field(min_length=1, description="The conversation so far, oldest first.")
    tools: list[Tool] | None = Field(
        default=None, min_length=1, max_length=128, description="Tools the model may call."
    )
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

    @model_validator(mode="after")
    def _tool_references_are_consistent(self) -> Self:
        if self.tools is not None:
            names = [tool.function.name for tool in self.tools]
            if duplicates := sorted({name for name in names if names.count(name) > 1}):
                raise ValueError(f"tool names must be unique; repeated: {', '.join(duplicates)}")
        seen_calls: set[str] = set()
        for position, message in enumerate(self.messages):
            if isinstance(message, AssistantMessage):
                for call in message.tool_calls or []:
                    if call.id in seen_calls:
                        raise ValueError(f"messages[{position}]: tool call id {call.id!r} is used twice")
                    seen_calls.add(call.id)
            elif isinstance(message, ToolMessage) and message.tool_call_id not in seen_calls:
                raise ValueError(
                    f"messages[{position}]: tool_call_id {message.tool_call_id!r} does not match any tool call "
                    "in an earlier assistant message"
                )
        return self


class StreamConfig(BaseConfig):
    """Configuration for `otter chat-completions stream`."""

    client: ClientConfig
    request: RequestConfig

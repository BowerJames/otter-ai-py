"""The package's input shapes: the conversation, the tools and the request settings.

Field names follow the Anthropic Messages API and its Python SDK: RequestSettings holds the
arguments to `client.messages.stream(...)` other than the system prompt, the conversation and the
tools. Only the parameters listed here are supported; anything provider-specific goes in
`extra_body`, including sampling settings (temperature, top_p, top_k), which the SDK no longer
takes but some providers do.

Messages and tools are checked for shape only: what the API refuses (an empty conversation,
unanswered tool calls, too many cache breakpoints) it refuses itself, with its own message.
Settings are checked when they're built.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from otter_core.config import BaseConfig

__all__ = [
    "AssistantMessage",
    "CacheControl",
    "RedactedThinkingBlock",
    "RequestSettings",
    "TextBlock",
    "ThinkingAdaptive",
    "ThinkingBlock",
    "ThinkingDisabled",
    "ThinkingEnabled",
    "Tool",
    "ToolChoiceAny",
    "ToolChoiceAuto",
    "ToolChoiceNone",
    "ToolChoiceTool",
    "ToolResultBlock",
    "ToolUseBlock",
    "UserMessage",
]

MIN_THINKING_BUDGET = 1024


class CacheControl(BaseConfig):
    """A prompt-cache breakpoint: the prompt up to and including this point is cached."""

    type: Literal["ephemeral"] = Field(description="The only cache type.")
    ttl: Literal["5m", "1h"] | None = Field(
        default=None, description="How long the entry lives: 5m (the default when omitted) or 1h."
    )


# --- Content blocks ------------------------------------------------------------------------


class TextBlock(BaseConfig):
    """Text, from the user or the model."""

    type: Literal["text"]
    text: str = Field(description="The text.")
    cache_control: CacheControl | None = Field(default=None, description="Make this block a cache breakpoint.")


class ThinkingBlock(BaseConfig):
    """The model's reasoning in an earlier turn. Send it back exactly as the turn's `message` event gave it."""

    type: Literal["thinking"]
    thinking: str = Field(description="The reasoning text; empty when the API omits it.")
    signature: str = Field(description="The API's signature over the reasoning; must be sent back unchanged.")


class RedactedThinkingBlock(BaseConfig):
    """Reasoning the API returned encrypted. Send it back exactly as received."""

    type: Literal["redacted_thinking"]
    data: str = Field(description="The encrypted reasoning.")


class ToolUseBlock(BaseConfig):
    """A tool call the model made in an earlier turn."""

    type: Literal["tool_use"]
    id: str = Field(description="The call's id; the matching tool_result refers to it.")
    name: str = Field(description="The tool called.")
    input: dict[str, JsonValue] = Field(default_factory=dict, description="The call's arguments.")
    cache_control: CacheControl | None = Field(default=None, description="Make this block a cache breakpoint.")


class ToolResultBlock(BaseConfig):
    """The result of one tool call, sent back to the model in a user message."""

    type: Literal["tool_result"]
    tool_use_id: str = Field(description="Id of the tool_use block this answers.")
    content: str | list[TextBlock] = Field(default="", description="The result, as text or text blocks.")
    is_error: bool | None = Field(default=None, description="Mark the call as failed; the content says why.")
    cache_control: CacheControl | None = Field(default=None, description="Make this block a cache breakpoint.")


UserBlock = Annotated[TextBlock | ToolResultBlock, Field(discriminator="type")]
AssistantBlock = Annotated[
    TextBlock | ThinkingBlock | RedactedThinkingBlock | ToolUseBlock, Field(discriminator="type")
]


# --- Messages ------------------------------------------------------------------------------


class UserMessage(BaseConfig):
    """A user turn: text, or blocks (text and tool results)."""

    role: Literal["user"]
    content: str | list[UserBlock] = Field(
        description="A string, or a list of text and tool_result blocks. Tool results come first."
    )

    def blocks(self) -> list[TextBlock | ToolResultBlock]:
        return [TextBlock(type="text", text=self.content)] if isinstance(self.content, str) else list(self.content)


class AssistantMessage(BaseConfig):
    """An earlier model turn, or the start of one to continue (a prefill, as the last message)."""

    role: Literal["assistant"]
    content: str | list[AssistantBlock] = Field(
        description="A string, or a list of text, thinking, redacted_thinking and tool_use blocks."
    )

    def blocks(self) -> list[TextBlock | ThinkingBlock | RedactedThinkingBlock | ToolUseBlock]:
        return [TextBlock(type="text", text=self.content)] if isinstance(self.content, str) else list(self.content)


Message = Annotated[UserMessage | AssistantMessage, Field(discriminator="role")]


# --- Tools and request settings --------------------------------------------------------------


class Tool(BaseConfig):
    """A tool the model may call."""

    name: str = Field(description="The tool's name, as the model will call it.")
    description: str | None = Field(
        default=None, description="What the tool does; the model uses it to decide when to call."
    )
    input_schema: dict[str, JsonValue] = Field(description="JSON Schema for the tool's input (an object).")
    strict: bool | None = Field(default=None, description="Ask the API to make inputs match the schema exactly.")
    cache_control: CacheControl | None = Field(default=None, description="Make this tool a cache breakpoint.")


class ToolChoiceAuto(BaseConfig):
    """The model decides whether to call tools."""

    type: Literal["auto"]
    disable_parallel_tool_use: bool | None = Field(default=None, description="At most one tool call per turn.")


class ToolChoiceAny(BaseConfig):
    """The model must call some tool."""

    type: Literal["any"]
    disable_parallel_tool_use: bool | None = Field(default=None, description="Exactly one tool call per turn.")


class ToolChoiceTool(BaseConfig):
    """The model must call the named tool."""

    type: Literal["tool"]
    name: str = Field(description="The tool to call; one of the call's tools.")
    disable_parallel_tool_use: bool | None = Field(default=None, description="Exactly one tool call per turn.")


class ToolChoiceNone(BaseConfig):
    """The model must not call tools."""

    type: Literal["none"]


ToolChoice = Annotated[
    ToolChoiceAuto | ToolChoiceAny | ToolChoiceTool | ToolChoiceNone, Field(discriminator="type")
]


class ThinkingEnabled(BaseConfig):
    """Thinking with a token budget."""

    type: Literal["enabled"]
    budget_tokens: int = Field(ge=MIN_THINKING_BUDGET, description="Tokens the model may think for; below max_tokens.")
    display: Literal["summarized", "omitted"] | None = Field(default=None, description="How thinking text is returned.")


class ThinkingAdaptive(BaseConfig):
    """The model decides how much to think."""

    type: Literal["adaptive"]
    display: Literal["summarized", "omitted"] | None = Field(default=None, description="How thinking text is returned.")


class ThinkingDisabled(BaseConfig):
    """No thinking, where the model allows it."""

    type: Literal["disabled"]


Thinking = Annotated[ThinkingEnabled | ThinkingAdaptive | ThinkingDisabled, Field(discriminator="type")]


class RequestSettings(BaseConfig):
    """How to ask: every argument to `messages.stream(...)` except the system prompt, the
    conversation and the tools. Unset fields are not sent."""

    model: str = Field(min_length=1, description="The provider's model identifier.")
    max_tokens: int = Field(ge=1, description="Cap on generated tokens, thinking included; required by the API.")
    tool_choice: ToolChoice | None = Field(default=None, description="Whether and which tools the model must call.")
    thinking: Thinking | None = Field(default=None, description="Thinking settings; omit for the model's default.")
    cache_control: CacheControl | None = Field(
        default=None,
        description=(
            "Automatic caching: a breakpoint on the last cacheable block, moving forward as the "
            "conversation grows. Counts as one of the 4 breakpoints."
        ),
    )
    stop_sequences: list[str] | None = Field(default=None, min_length=1, description="Sequences that end generation.")
    extra_body: dict[str, JsonValue] = Field(
        default_factory=dict, description="Provider-specific fields, merged into the request body as-is."
    )

    @model_validator(mode="after")
    def _thinking_fits(self) -> Self:
        if isinstance(self.thinking, ThinkingEnabled) and self.thinking.budget_tokens >= self.max_tokens:
            raise ValueError("thinking.budget_tokens must be less than max_tokens")
        return self


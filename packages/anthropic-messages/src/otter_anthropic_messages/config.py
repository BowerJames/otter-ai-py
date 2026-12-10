"""The package's input contract: what a stream config may contain.

Field names follow the Anthropic Messages API and its Python SDK. `client` holds the arguments
to `AsyncAnthropic(...)` and `request` the arguments to `client.messages.stream(...)`. Only the
parameters listed here are supported; anything provider-specific goes in `extra_body`, including
sampling settings (temperature, top_p, top_k), which the SDK no longer takes but some providers do.

Rules the API enforces one request at a time are checked when a config loads instead: tool
results answer the tool calls just before them, and prompt-cache breakpoints are at most 4
with longer TTLs first.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from collections.abc import Iterator
from typing import Annotated, Literal, Self

from pydantic import Field, HttpUrl, JsonValue, StringConstraints, model_validator

from otter_core.config import BaseConfig, EnvSecret

__all__ = [
    "AssistantMessage",
    "CacheControl",
    "ClientConfig",
    "RedactedThinkingBlock",
    "RequestConfig",
    "StreamConfig",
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

MAX_CACHE_BREAKPOINTS = 4
MIN_THINKING_BUDGET = 1024

ToolName = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]


class ClientConfig(BaseConfig):
    """How to reach the API: the arguments to `AsyncAnthropic(...)`."""

    base_url: HttpUrl = Field(description="Base URL of the Messages API, without /v1/messages.")
    api_key: EnvSecret = Field(description="API key, as an environment variable reference like ${ANTHROPIC_API_KEY}.")
    timeout: float = Field(default=60, gt=0, description="Request timeout in seconds.")
    max_retries: int = Field(default=2, ge=0, description="Retries on connection errors, 429 and 5xx.")


class CacheControl(BaseConfig):
    """A prompt-cache breakpoint: the prompt up to and including this point is cached."""

    type: Literal["ephemeral"] = Field(description="The only cache type.")
    ttl: Literal["5m", "1h"] | None = Field(
        default=None, description="How long the entry lives: 5m (the default when omitted) or 1h."
    )

    @property
    def lifetime(self) -> Literal["5m", "1h"]:
        return self.ttl or "5m"


# --- Content blocks ------------------------------------------------------------------------


class TextBlock(BaseConfig):
    """Text, from the user or the model, or a part of the system prompt."""

    type: Literal["text"]
    text: str = Field(min_length=1, description="The text.")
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
    id: str = Field(min_length=1, description="The call's id; the matching tool_result refers to it.")
    name: ToolName = Field(description="The tool called.")
    input: dict[str, JsonValue] = Field(default_factory=dict, description="The call's arguments.")
    cache_control: CacheControl | None = Field(default=None, description="Make this block a cache breakpoint.")


class ToolResultBlock(BaseConfig):
    """The result of one tool call, sent back to the model in a user message."""

    type: Literal["tool_result"]
    tool_use_id: str = Field(min_length=1, description="Id of the tool_use block this answers.")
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
    content: Annotated[str, StringConstraints(min_length=1)] | Annotated[list[UserBlock], Field(min_length=1)] = (
        Field(description="A string, or a list of text and tool_result blocks. Tool results come first.")
    )

    def blocks(self) -> list[TextBlock | ToolResultBlock]:
        return [TextBlock(type="text", text=self.content)] if isinstance(self.content, str) else list(self.content)


class AssistantMessage(BaseConfig):
    """An earlier model turn, or the start of one to continue (a prefill, as the last message)."""

    role: Literal["assistant"]
    content: (
        Annotated[str, StringConstraints(min_length=1)] | Annotated[list[AssistantBlock], Field(min_length=1)]
    ) = Field(description="A string, or a list of text, thinking, redacted_thinking and tool_use blocks.")

    def blocks(self) -> list[TextBlock | ThinkingBlock | RedactedThinkingBlock | ToolUseBlock]:
        return [TextBlock(type="text", text=self.content)] if isinstance(self.content, str) else list(self.content)


Message = Annotated[UserMessage | AssistantMessage, Field(discriminator="role")]


# --- Tools and request settings --------------------------------------------------------------


class Tool(BaseConfig):
    """A tool the model may call."""

    name: ToolName = Field(description="Letters, digits, _ and -; at most 64 characters.")
    description: str | None = Field(
        default=None, min_length=1, description="What the tool does; the model uses it to decide when to call."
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
    name: ToolName = Field(description="The tool to call; one of request.tools.")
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


class RequestConfig(BaseConfig):
    """What to ask for: the arguments to `messages.stream(...)`. Unset fields are not sent."""

    model: str = Field(min_length=1, description="The provider's model identifier.")
    max_tokens: int = Field(ge=1, description="Cap on generated tokens, thinking included; required by the API.")
    system: Annotated[str, StringConstraints(min_length=1)] | Annotated[list[TextBlock], Field(min_length=1)] | None = (
        Field(default=None, description="Instructions: a string, or text blocks so one can be a cache breakpoint.")
    )
    messages: list[Message] = Field(min_length=1, description="The conversation so far, oldest first.")
    tools: list[Tool] | None = Field(default=None, min_length=1, description="Tools the model may call.")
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
    def _consistent(self) -> Self:
        self._check_tools()
        self._check_tool_results()
        self._check_cache_breakpoints()
        if isinstance(self.thinking, ThinkingEnabled) and self.thinking.budget_tokens >= self.max_tokens:
            raise ValueError("thinking.budget_tokens must be less than max_tokens")
        return self

    def _check_tools(self) -> None:
        names = [tool.name for tool in self.tools or []]
        if duplicates := sorted({name for name in names if names.count(name) > 1}):
            raise ValueError(f"tool names must be unique; repeated: {', '.join(duplicates)}")
        if isinstance(self.tool_choice, ToolChoiceTool) and self.tool_choice.name not in names:
            raise ValueError(f"tool_choice names {self.tool_choice.name!r}, which is not in tools")

    def _check_tool_results(self) -> None:
        """Each assistant tool_use is answered by a tool_result in the next (user) message, and
        tool_result blocks answer only the tool calls just before them, ahead of any text."""
        seen: set[str] = set()
        previous_calls: list[str] = []
        for position, message in enumerate(self.messages):
            where = f"messages[{position}]"
            if isinstance(message, AssistantMessage):
                if previous_calls:
                    raise ValueError(f"{where}: the tool calls before it have no tool_result in between")
                previous_calls = [block.id for block in message.blocks() if isinstance(block, ToolUseBlock)]
                for call_id in previous_calls:
                    if call_id in seen:
                        raise ValueError(f"{where}: tool_use id {call_id!r} is used twice")
                    seen.add(call_id)
                continue
            blocks = message.blocks()
            results = [block.tool_use_id for block in blocks if isinstance(block, ToolResultBlock)]
            if any(isinstance(block, ToolResultBlock) for block in blocks[len(results) :]):
                raise ValueError(f"{where}: tool_result blocks must come before any text")
            if unknown := [call_id for call_id in results if call_id not in previous_calls]:
                raise ValueError(
                    f"{where}: tool_result for {', '.join(map(repr, unknown))}, which the assistant message just "
                    "before did not call"
                )
            if unanswered := [call_id for call_id in previous_calls if call_id not in results]:
                raise ValueError(f"{where}: no tool_result for tool call {', '.join(map(repr, unanswered))}")
            previous_calls = []

    def _check_cache_breakpoints(self) -> None:
        """At most 4 breakpoints; in render order (tools, system, messages), no 1h entry after a
        5m one; and an explicit marker on the last block agrees with automatic caching's TTL."""
        markers = list(self._explicit_breakpoints())
        total = len(markers) + (self.cache_control is not None)
        if total > MAX_CACHE_BREAKPOINTS:
            raise ValueError(f"{total} cache breakpoints; a request may have at most {MAX_CACHE_BREAKPOINTS}")
        ordered = [*markers, *([("cache_control", self.cache_control)] if self.cache_control is not None else [])]
        short: str | None = None
        for where, marker in ordered:
            if marker.lifetime == "5m":
                short = short or where
            elif short is not None:
                raise ValueError(f"{where}: a 1h cache breakpoint cannot come after the 5m one at {short}")
        last = self.messages[-1].blocks()[-1]
        last_marker = getattr(last, "cache_control", None)
        if self.cache_control is not None and last_marker is not None and last_marker.lifetime != self.cache_control.lifetime:
            raise ValueError("the last block's cache_control TTL differs from the top-level cache_control TTL")

    def _explicit_breakpoints(self) -> Iterator[tuple[str, CacheControl]]:
        for index, tool in enumerate(self.tools or []):
            if tool.cache_control is not None:
                yield f"tools[{index}]", tool.cache_control
        for index, block in enumerate(self.system if isinstance(self.system, list) else []):
            if block.cache_control is not None:
                yield f"system[{index}]", block.cache_control
        for position, message in enumerate(self.messages):
            for index, item in enumerate(message.blocks()):
                marker = getattr(item, "cache_control", None)
                if marker is not None:
                    yield f"messages[{position}].content[{index}]", marker
                if isinstance(item, ToolResultBlock) and isinstance(item.content, list):
                    for inner, text in enumerate(item.content):
                        if text.cache_control is not None:
                            yield f"messages[{position}].content[{index}].content[{inner}]", text.cache_control


class StreamConfig(BaseConfig):
    """Configuration for `otter anthropic-messages stream`."""

    client: ClientConfig
    request: RequestConfig

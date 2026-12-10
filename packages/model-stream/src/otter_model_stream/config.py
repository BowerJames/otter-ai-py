"""The package's input contract: one model turn, through a chosen protocol, with the
conversation in a neutral shape every protocol accepts.

`client` and `request` are the chosen protocol package's own settings (its ClientConfig, and its
RequestConfig without the conversation), so nothing about the protocol is translated or lost.
The conversation (system_message, messages, tools) is neutral; an adapter per protocol converts
it. service.prepare checks the whole result against the protocol's own config.

Reasoning blocks record the protocol that produced them. Opaque fields (`signature`,
`encrypted`) only work with that protocol, so adapters send them only there; plain reasoning
text goes wherever the protocol accepts it.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, StringConstraints, model_validator

from otter_core.config import BaseConfig

__all__ = [
    "PROTOCOLS",
    "AssistantMessage",
    "Caching",
    "ModelConfig",
    "ReasoningBlock",
    "StreamConfig",
    "TextBlock",
    "Tool",
    "ToolCallBlock",
    "ToolMessage",
    "UserMessage",
]

Protocol = Literal["chat-completions", "anthropic-messages"]
PROTOCOLS: tuple[Protocol, ...] = ("chat-completions", "anthropic-messages")
"""Supported protocols, named after the packages that implement them."""

ToolName = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
CacheTTL = Literal["none", "5m", "1h"]


class Caching(BaseConfig):
    """Where prompt-cache breakpoints go. anthropic-messages only: other protocols' providers
    cache on their own, and a config for them must leave this out."""

    system: CacheTTL = Field(
        default="none", description="A breakpoint after tools and system_message: none, 5m or 1h."
    )
    conversation: CacheTTL = Field(
        default="none", description="Automatic caching of the growing conversation: none, 5m or 1h."
    )


# --- The conversation ------------------------------------------------------------------------


class TextBlock(BaseConfig):
    """Text the model wrote."""

    type: Literal["text"]
    text: str = Field(min_length=1)


class ReasoningBlock(BaseConfig):
    """The model's reasoning. Send it back as the `message` event gave it."""

    type: Literal["reasoning"]
    text: str = Field(default="", description="The reasoning text; empty when the API withheld it.")
    protocol: Protocol | None = Field(default=None, description="The protocol that produced it.")
    signature: str | None = Field(default=None, description="The API's signature; only valid for `protocol`.")
    encrypted: str | None = Field(default=None, description="Encrypted reasoning; only valid for `protocol`.")

    @model_validator(mode="after")
    def _opaque_fields_name_their_protocol(self) -> Self:
        if (self.signature is not None or self.encrypted is not None) and self.protocol is None:
            raise ValueError("reasoning with a signature or encrypted data must say which protocol produced it")
        return self


class ToolCallBlock(BaseConfig):
    """A tool call the model made."""

    type: Literal["tool_call"]
    id: str = Field(min_length=1, description="The call's id; the matching tool message refers to it.")
    name: ToolName = Field(description="The tool called.")
    arguments: dict[str, JsonValue] | str = Field(
        default_factory=dict, description="A mapping, or JSON text exactly as the model produced it."
    )


AssistantBlock = Annotated[TextBlock | ReasoningBlock | ToolCallBlock, Field(discriminator="type")]


class UserMessage(BaseConfig):
    """A message from the user."""

    role: Literal["user"]
    content: str = Field(min_length=1, description="The message text.")


class AssistantMessage(BaseConfig):
    """An earlier model turn, as its `message` event gave it, or plain text."""

    role: Literal["assistant"]
    content: Annotated[str, StringConstraints(min_length=1)] | Annotated[list[AssistantBlock], Field(min_length=1)] = (
        Field(description="Text, or text, reasoning and tool_call blocks in the order the model produced them.")
    )

    def blocks(self) -> list[TextBlock | ReasoningBlock | ToolCallBlock]:
        return [TextBlock(type="text", text=self.content)] if isinstance(self.content, str) else list(self.content)

    def tool_calls(self) -> list[ToolCallBlock]:
        return [block for block in self.blocks() if isinstance(block, ToolCallBlock)]


class ToolMessage(BaseConfig):
    """The result of one tool call."""

    role: Literal["tool"]
    tool_call_id: str = Field(min_length=1, description="Id of the tool call this answers.")
    content: str = Field(description="The result, as text (often JSON).")
    is_error: bool | None = Field(default=None, description="Mark the call as failed; the content says why.")


Message = Annotated[UserMessage | AssistantMessage | ToolMessage, Field(discriminator="role")]


class Tool(BaseConfig):
    """A tool the model may call."""

    name: ToolName = Field(description="Letters, digits, _ and -; at most 64 characters.")
    description: str | None = Field(default=None, min_length=1, description="What it does; guides when to call it.")
    parameters: dict[str, JsonValue] | None = Field(
        default=None, description="JSON Schema for the arguments (an object); omit if it takes none."
    )
    strict: bool | None = Field(default=None, description="Ask the API to make arguments match the schema exactly.")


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


# --- The model and the turn ------------------------------------------------------------------


class ModelConfig(BaseConfig):
    """A model, without any conversation: which protocol, and that protocol's own settings.
    A model component: local/components/model-stream/model/<name>.yaml holds one."""

    protocol: Protocol = Field(description="The protocol to use, named after its package.")
    client: dict[str, JsonValue] = Field(
        description="The protocol's ClientConfig: base_url, api_key (an ${ENV_VAR} reference), timeout, max_retries."
    )
    request: dict[str, JsonValue] = Field(
        description="The protocol's RequestConfig without the conversation (no system, messages or tools)."
    )
    caching: Caching | None = Field(default=None, description="Prompt-cache breakpoints (anthropic-messages only).")

    @model_validator(mode="after")
    def _caching_only_for_anthropic(self) -> Self:
        if self.caching is not None and self.protocol != "anthropic-messages":
            raise ValueError(f"caching applies to anthropic-messages only, not {self.protocol}")
        return self


class StreamConfig(BaseConfig):
    """Configuration for `otter model-stream stream`: which model, plus one turn's conversation."""

    model: Annotated[str, Field(min_length=1)] | ModelConfig = Field(
        description=(
            "The model: a model component's name (in local/components/model-stream/model/) or path, "
            "or its settings written inline."
        )
    )
    system_message: str | None = Field(default=None, min_length=1, description="Instructions for the model.")
    tools: list[Tool] = Field(default_factory=list, description="Tools the model may call.")
    messages: list[Message] = Field(default_factory=list, description="The conversation so far, oldest first.")

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.system_message is None and not self.messages:
            raise ValueError("give a system_message, messages, or both")
        check_conversation(self.messages, self.tools)
        return self

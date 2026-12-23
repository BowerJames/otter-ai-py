"""The neutral conversation: the messages every protocol accepts, and that model-stream's events
carry. config.py, events.py and interfaces.py all build on it, so it sits below them.

Reasoning blocks record the protocol that produced them. Opaque fields (`id`, `signature`,
`encrypted`) only work with that protocol, so adapters send them only there; plain reasoning
text goes wherever the protocol accepts it.

A tool call keeps the name the model gave it, whatever it is: a name that matches no tool is
answered with an error, never refused here.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, StringConstraints, model_validator

from otter_core.config import BaseConfig

__all__ = [
    "PROTOCOLS",
    "AssistantBlock",
    "AssistantMessage",
    "Message",
    "Protocol",
    "ReasoningBlock",
    "TextBlock",
    "ToolCallBlock",
    "ToolMessage",
    "UserMessage",
]

Protocol = Literal["chat-completions", "anthropic-messages", "openai-responses"]
PROTOCOLS: tuple[Protocol, ...] = ("chat-completions", "anthropic-messages", "openai-responses")
"""Supported protocols, named after the packages that implement them."""


# --- The conversation ------------------------------------------------------------------------


class TextBlock(BaseConfig):
    """Text the model wrote."""

    type: Literal["text"]
    text: str = Field(min_length=1)


class ReasoningBlock(BaseConfig):
    """The model's reasoning. Send it back as the `assistant_message` event gave it."""

    type: Literal["reasoning"]
    text: str = Field(default="", description="The reasoning text; empty when the API withheld it.")
    protocol: Protocol | None = Field(default=None, description="The protocol that produced it.")
    id: str | None = Field(default=None, description="The API's id for the reasoning; only valid for `protocol`.")
    signature: str | None = Field(default=None, description="The API's signature; only valid for `protocol`.")
    encrypted: str | None = Field(default=None, description="Encrypted reasoning; only valid for `protocol`.")

    @model_validator(mode="after")
    def _opaque_fields_name_their_protocol(self) -> Self:
        if (self.id is not None or self.signature is not None or self.encrypted is not None) and self.protocol is None:
            raise ValueError("reasoning with an id, a signature or encrypted data must say which protocol produced it")
        return self


class ToolCallBlock(BaseConfig):
    """A tool call the model made."""

    type: Literal["tool_call"]
    id: str = Field(min_length=1, description="The call's id; the matching tool message refers to it.")
    name: str = Field(min_length=1, description="The tool called, as the model named it.")
    arguments: dict[str, JsonValue] | str = Field(
        default_factory=dict, description="A mapping, or JSON text exactly as the model produced it."
    )


AssistantBlock = Annotated[TextBlock | ReasoningBlock | ToolCallBlock, Field(discriminator="type")]


class UserMessage(BaseConfig):
    """A message from the user."""

    role: Literal["user"]
    content: str = Field(min_length=1, description="The message text.")


class AssistantMessage(BaseConfig):
    """An earlier model turn, as its `assistant_message` event gave it, or plain text."""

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

"""The neutral conversation: the messages every protocol accepts, and that model-stream's events
carry. config.py, events.py and interfaces.py all build on it, so it sits below them.

Reasoning blocks record their origin: the provider and protocol that produced them, e.g.
`some-provider/anthropic-messages`. Opaque fields (`id`, `signature`, `encrypted`) are valid only
there, so a model sends them back only to its own origin; plain reasoning text has no such tie.

A tool call keeps the name the model gave it, whatever it is: a name that matches no tool is
answered with an error, never refused here.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, StringConstraints, model_validator

from otter_core.config import BaseConfig

__all__ = [
    "AssistantBlock",
    "AssistantMessage",
    "Message",
    "ReasoningBlock",
    "TextBlock",
    "ToolCallBlock",
    "ToolMessage",
    "UserMessage",
]

# --- The conversation ------------------------------------------------------------------------


class TextBlock(BaseConfig):
    """Text the model wrote."""

    type: Literal["text"]
    text: str = Field(min_length=1)


class ReasoningBlock(BaseConfig):
    """The model's reasoning. Send it back as the `assistant_message` event gave it."""

    type: Literal["reasoning"]
    text: str = Field(default="", description="The reasoning text; empty when the API withheld it.")
    origin: str | None = Field(
        default=None,
        min_length=1,
        description="Where it came from: the provider and protocol that produced it, e.g. openai/openai-responses.",
    )
    id: str | None = Field(default=None, description="The API's id for the reasoning; only valid at `origin`.")
    signature: str | None = Field(default=None, description="The API's signature; only valid at `origin`.")
    encrypted: str | None = Field(default=None, description="Encrypted reasoning; only valid at `origin`.")

    @model_validator(mode="after")
    def _opaque_fields_name_their_origin(self) -> Self:
        if (self.id is not None or self.signature is not None or self.encrypted is not None) and self.origin is None:
            raise ValueError("reasoning with an id, a signature or encrypted data must say where it came from (origin)")
        return self

    def opaque(self) -> bool:
        """Whether it carries an id, a signature or encrypted data, valid only at its origin."""
        return self.id is not None or self.signature is not None or self.encrypted is not None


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

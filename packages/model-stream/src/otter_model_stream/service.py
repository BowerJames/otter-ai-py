"""What a model is, and the neutral turn every protocol package builds. Async and CLI-free.

model-stream names no protocol. A protocol package (chat-completions, anthropic-messages,
openai-responses) builds models that meet `Model`: the neutral conversation goes in, neutral events
come out. Each feeds what its stream says into a `Turn`, which yields the deltas as they come and
the turn's AssistantMessageEvent at the end, so every protocol assembles a turn the same way.

The interface code that runs conversations expects is its own to declare (agent-loop's `Model` is
a callable); `Model` here is what model-stream promises, and every protocol package's model fits it.
"""

from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from typing import Literal
from typing import Protocol as Interface

from pydantic import JsonValue

from otter_core.errors import OtterError
from otter_model_stream.conversation import (
    AssistantBlock,
    AssistantMessage,
    ReasoningBlock,
    TextBlock,
    ToolMessage,
    UserMessage,
)
from otter_model_stream.events import (
    AssistantMessageEvent,
    FinishReason,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
    ToolCallDelta,
    Usage,
)
from otter_tools.config import Tool
from otter_tools.conversation import ToolCallBlock

__all__ = ["ConversationMessage", "Model", "ModelStreamError", "Turn"]

ConversationMessage = UserMessage | AssistantMessage | ToolMessage
"""A message of the neutral conversation."""


class ModelStreamError(OtterError):
    """The neutral conversation can't be expressed in a model's protocol, or a turn can't be built."""


class Model(Interface):
    """A model: each call streams one turn of the neutral conversation as neutral events. Wrap the
    call in contextlib.aclosing; `aclose()` releases the model's connections."""

    def __call__(
        self,
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[Tool] = (),
    ) -> AsyncGenerator[StreamEvent]: ...

    async def aclose(self) -> None: ...


@dataclass
class _Draft:
    """One block of the turn while it streams."""

    kind: Literal["text", "reasoning", "tool_call"]
    text: str = ""
    signature: str | None = None
    id: str | None = None
    encrypted: str | None = None
    call_id: str | None = None
    name: str | None = None
    arguments: str | dict[str, JsonValue] = ""
    number: int = 0  # a tool call's number in the turn, in the order calls began


@dataclass
class Turn:
    """One turn as a protocol's stream builds it. Blocks are kept by the position the protocol
    gives them (a content index, an output index) and come out in that order; reasoning is tagged
    with `origin`, the provider and protocol producing it.

    The delta methods return the event to yield, or None when there is nothing new. `draft()` gives
    a block to complete with what the stream says at its end (a signature, an id, the whole text).
    `event()` is the turn's AssistantMessageEvent."""

    origin: str
    _drafts: dict[int, _Draft] = field(default_factory=dict)
    _calls: int = 0

    def draft(self, position: int, kind: Literal["text", "reasoning", "tool_call"]) -> _Draft:
        """The block at `position`, begun as `kind` if it is new."""
        found = self._drafts.get(position)
        if found is None:
            found = self._drafts[position] = _Draft(kind=kind)
            if kind == "tool_call":
                found.number = self._calls
                self._calls += 1
        return found

    def text(self, position: int, piece: str) -> TextDelta | None:
        if not piece:
            return None
        self.draft(position, "text").text += piece
        return TextDelta(text=piece)

    def reasoning(self, position: int, piece: str) -> ReasoningDelta | None:
        if not piece:
            return None
        self.draft(position, "reasoning").text += piece
        return ReasoningDelta(text=piece)

    def call(
        self, position: int, *, id: str | None = None, name: str | None = None, arguments: str = ""
    ) -> ToolCallDelta | None:
        """A tool call's fragment: the first usually carries its id and name, later ones more of
        its arguments' JSON text."""
        draft = self.draft(position, "tool_call")
        draft.call_id = id or draft.call_id
        draft.name = name or draft.name
        if arguments and isinstance(draft.arguments, str):
            draft.arguments += arguments
        if not (id or name or arguments):
            return None
        return ToolCallDelta(index=draft.number, id=id or None, name=name or None, arguments=arguments)

    def message(self) -> AssistantMessage | None:
        """The turn as the conversation's assistant message; None if it produced no content. A
        text block with no text says nothing and is left out."""
        blocks: list[AssistantBlock] = []
        for position in sorted(self._drafts):
            draft = self._drafts[position]
            if draft.kind == "text":
                if draft.text:
                    blocks.append(TextBlock(type="text", text=draft.text))
            elif draft.kind == "reasoning":
                blocks.append(
                    ReasoningBlock(
                        type="reasoning",
                        text=draft.text,
                        origin=self.origin,
                        id=draft.id,
                        signature=draft.signature,
                        encrypted=draft.encrypted,
                    )
                )
            else:
                if draft.call_id is None or draft.name is None:
                    missing = "an id" if draft.call_id is None else "a name"
                    raise ModelStreamError(f"tool call {draft.number} arrived without {missing}")
                blocks.append(ToolCallBlock(type="tool_call", id=draft.call_id, name=draft.name, arguments=draft.arguments))
        return AssistantMessage(role="assistant", content=blocks) if blocks else None

    def calls(self) -> int:
        """How many tool calls the turn has begun."""
        return self._calls

    def event(self, *, reason: FinishReason, provider_reason: str | None, usage: Usage | None) -> AssistantMessageEvent:
        return AssistantMessageEvent(message=self.message(), reason=reason, provider_reason=provider_reason, usage=usage)

"""What the catalog asks of a provider, and of what a provider lists.

These are structural: a provider package (zai-coding-plan, openai, ...) never imports the catalog.
It keeps its own types, and meets these by shape, which the type checker confirms wherever a
provider is handed to `catalog()`. One that accepts fewer thinking levels than these promise
doesn't fit. Protocols are named by text (chat-completions, ...): each provider says which it
speaks, and refuses the rest.
"""

from collections.abc import Mapping, Sequence
from typing import Literal
from typing import Protocol as Interface

from pydantic import JsonValue, SecretStr

from otter_chat_stream.service import Model

__all__ = ["THINKING_LEVELS", "Provider", "Summary", "ThinkingLevel"]

ThinkingLevel = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
THINKING_LEVELS: tuple[ThinkingLevel, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
"""The shared thinking scale, least to most: each provider sends a level as the nearest its model
supports."""


class Summary(Interface):
    """One of a provider's models, as its `chat_models()` lists it."""

    @property
    def provider(self) -> str: ...
    @property
    def id(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def protocols(self) -> Sequence[str]:
        """The protocols it can be used over."""
        ...
    @property
    def reasoning(self) -> bool: ...
    @property
    def efforts(self) -> Sequence[ThinkingLevel]:
        """Its effort levels, lowest first; empty if it has none."""
        ...
    @property
    def tool_call(self) -> bool: ...
    @property
    def context(self) -> int:
        """Context window, in tokens."""
        ...
    @property
    def output(self) -> int:
        """Most output tokens."""
        ...


class Provider(Interface):
    """Knows one provider's models and builds them: a provider package's provider."""

    @property
    def id(self) -> str:
        """The id the catalog routes by, e.g. openai."""
        ...

    def chat_models(self) -> Sequence[Summary]:
        """The models `chat_model()` builds."""
        ...

    def chat_model(
        self,
        model: str,
        *,
        protocol: str,
        api_key: SecretStr,
        thinking: ThinkingLevel | None = None,
        overrides: Mapping[str, JsonValue] = ...,
    ) -> Model:
        """`model` over `protocol`, at `thinking` (None sends no thinking settings), with the
        request fields in `overrides` applied last. Raises when the provider can't build it."""
        ...

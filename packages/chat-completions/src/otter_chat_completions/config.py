"""What a chat-completions model is built with: its request settings, and the dialect a provider
fills where it departs from the standard.

Settings are the rest of the request as JSON (`model`, `max_tokens`, `reasoning_effort`, ...),
sent as given; the conversion's own fields are not settings. What the API refuses arrives as its
own error.

The dialect's points each default to the standard, so a provider that speaks the standard exactly
fills none. Reasoning is the one point today: the standard has no reasoning in its stream and
takes none back, while a provider may stream it in a field of its own and want it back on the
assistant message. Which providers do, and in which field, is each provider package's knowledge.
"""

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import JsonValue

__all__ = ["OWN_FIELDS", "STANDARD", "ChatDialect", "JsonObject"]

JsonObject = dict[str, JsonValue]

OWN_FIELDS = ("messages", "tools", "stream")
"""Request fields the standard conversion sets from the call: settings can't set them."""


def _no_reasoning(delta: JsonObject) -> str | None:
    return None


def _drop_reasoning(text: str) -> JsonObject:
    return {}


@dataclass(frozen=True)
class ChatDialect:
    """Where a provider departs from the chat-completions standard. Give only the points it fills."""

    read_reasoning: Callable[[JsonObject], str | None] = _no_reasoning
    """The reasoning text in a streamed delta (the delta's JSON as sent), or None. Standard: none."""

    write_reasoning: Callable[[str], JsonObject] = _drop_reasoning
    """The fields that carry a turn's plain reasoning text back on its assistant message. Standard:
    none, so reasoning isn't sent back."""


STANDARD = ChatDialect()
"""The chat-completions standard, with no departures."""

"""What an openai-responses model is built with: its request settings.

Settings are the rest of the request as JSON (`model`, `reasoning`, `max_output_tokens`,
`prompt_cache_key`, ...), sent as given; the conversion's own fields are not settings. What the API
refuses arrives as its own error. The protocol has no dialect points yet.

The conversion keeps every request stateless: `store` is off, and each turn asks for its reasoning
encrypted, so the next request can send it back. Those fields are the conversion's own.
"""

from pydantic import JsonValue

__all__ = ["INCLUDE", "OWN_FIELDS", "JsonObject"]

JsonObject = dict[str, JsonValue]

INCLUDE: list[JsonValue] = ["reasoning.encrypted_content"]
"""What every request asks the API to include: the turn's reasoning, encrypted, to send back."""

OWN_FIELDS = ("instructions", "input", "tools", "stream", "store", "include")
"""Request fields the standard conversion sets from the call: settings can't set them."""

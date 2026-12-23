"""What an anthropic-messages model is built with: its request settings.

Settings are the rest of the request as JSON (`model`, `max_tokens`, `thinking`, `cache_control`,
...), sent as given; the conversion's own fields are not settings. What the API refuses arrives as
its own error. The protocol has no dialect points yet: the providers that speak it differ only in
their settings, which are theirs to give.
"""

from pydantic import JsonValue

__all__ = ["OWN_FIELDS", "REQUIRED_FIELDS", "JsonObject"]

JsonObject = dict[str, JsonValue]

OWN_FIELDS = ("system", "messages", "tools", "stream")
"""Request fields the standard conversion sets from the call: settings can't set them."""

REQUIRED_FIELDS = ("model", "max_tokens")
"""Request fields the standard requires, which only settings give."""

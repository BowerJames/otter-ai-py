"""What an openai-realtime model is built with: its session settings.

Settings are the protocol's own session as JSON (`model`, `instructions`, `tools`,
`output_modalities`, `audio`, `max_output_tokens`, ...), sent as given. What the API refuses arrives
as its own error. The protocol has no dialect points yet.
"""

from collections.abc import Mapping

from pydantic import JsonValue

__all__ = ["JsonObject", "laid_over"]

JsonObject = dict[str, JsonValue]


def laid_over(base: Mapping[str, JsonValue], over: Mapping[str, JsonValue]) -> JsonObject:
    """`over` laid over `base`: objects are merged, at any depth; anything else is replaced."""
    merged = dict(base)
    for key, value in over.items():
        below = merged.get(key)
        merged[key] = laid_over(below, value) if isinstance(below, dict) and isinstance(value, dict) else value
    return merged

"""The package's input contract: the types a tool's config is made of."""

from pydantic import JsonValue

__all__ = ["Parameters"]

Parameters = dict[str, JsonValue]
"""JSON Schema for a tool's arguments (an object), as the model sees it in the tool's definition."""

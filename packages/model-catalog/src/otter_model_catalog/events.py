"""The package's output contract: what the catalog reports about the models it builds.

A model built from the catalog yields model-stream's neutral events (otter_model_stream.events).
Before building one, `Catalog.resolve` gives a Resolution: what would be built, over which
protocol and why, and how the requested thinking level was mapped. `Catalog.models` lists a
provider's models as ModelSummary objects.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

__all__ = ["ModelSummary", "Resolution", "ThinkingChoice"]


class _Output(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ThinkingChoice(_Output):
    """How a requested thinking level was mapped onto what the model offers."""

    requested: str = Field(description="The level asked for, on the shared scale.")
    applied: str | None = Field(description="What is sent, e.g. `effort: high` or `toggle off`; null if nothing.")
    notes: list[str] = Field(default_factory=list, description="Why the result differs from the request, if it does.")


class Resolution(_Output):
    """What the catalog would build: a protocol streamer with these arguments, made a neutral model."""

    type: Literal["resolution"] = "resolution"
    provider: str
    model: str
    protocol: str
    protocol_reason: str = Field(description="Why this protocol: asked for, models.dev's, or the only one configured.")
    thinking: ThinkingChoice | None = Field(default=None, description="Null when no thinking level was given.")
    streamer: str = Field(description="The protocol streamer's factory, as a component names it.")
    arguments: dict[str, JsonValue] = Field(
        description="The streamer's arguments in full; the API key masked, or null when the catalog has none."
    )


class ModelSummary(_Output):
    """One of a provider's models: what it supports, and where its data came from."""

    type: Literal["model"] = "model"
    provider: str
    id: str
    name: str
    source: str = Field(description="models.dev, the provider file, or models.dev corrected by the provider file.")
    protocol: str | None = Field(description="The protocol used when none is asked for; null if one must be chosen.")
    protocols: list[str] = Field(description="Every protocol the catalog can use it over.")
    reasoning: bool
    thinking_options: list[dict[str, JsonValue]] = Field(description="Its thinking options, as models.dev gives them.")
    tool_call: bool
    context: int | None = Field(description="Context window, in tokens.")
    output: int | None = Field(description="Most tokens one turn can generate.")
    deprecated: bool

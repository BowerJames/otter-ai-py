"""The package's output contract: what the catalog reports about the streams it builds.

The stream itself yields model-stream's neutral events (otter_model_stream.events). Before
them, the `stream` command prints and records a Resolution: what was built, over which protocol
and why, and how the requested thinking level was mapped. `update` reports an UpdateSummary.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from otter_model_stream.config import Caching

__all__ = ["Resolution", "ThinkingChoice", "UpdateSummary"]


class _Output(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ThinkingChoice(_Output):
    """How a requested thinking level was mapped onto what the model offers."""

    requested: str = Field(description="The level asked for, on the shared scale.")
    applied: str | None = Field(
        description="What is sent, e.g. `effort: high` or `toggle off`; null if nothing."
    )
    notes: list[str] = Field(default_factory=list, description="Why the result differs from the request, if it does.")


class Resolution(_Output):
    """What the catalog built: the settings of a model-stream config, without the conversation.
    The API key appears as its reference."""

    type: Literal["resolution"] = "resolution"
    provider: str
    model: str
    protocol: str
    protocol_reason: str = Field(description="Why this protocol: asked for, models.dev's, or the only one configured.")
    thinking: ThinkingChoice | None = Field(default=None, description="Null when no thinking level was given.")
    client: dict[str, JsonValue] = Field(description="The protocol's client settings.")
    request: dict[str, JsonValue] = Field(description="The protocol's request settings, without the conversation.")
    caching: Caching | None = Field(default=None, description="Cache breakpoints (anthropic-messages only).")


class UpdateSummary(_Output):
    """The result of `update`: the snapshot now in use, and what changed in it."""

    source: str
    modified: bool = Field(description="False when models.dev reported no change since the last fetch.")
    fetched_at: datetime = Field(description="When the snapshot in use was downloaded.")
    providers: int
    models: int
    added: list[str] = Field(default_factory=list, description="New models, as provider/model.")
    removed: list[str] = Field(default_factory=list, description="Models no longer listed.")
    deprecated: list[str] = Field(default_factory=list, description="Models newly marked deprecated.")

"""The package's input contract: the provider data it ships, and the settings a model is chosen with.

Each provider the catalog knows ships two files in this package:

- `providers/<id>.yaml`, a ProviderConfig written by hand: how to use the provider over each
  protocol it speaks (the protocol streamer's arguments, how each kind of thinking is sent) and
  any corrections to models.dev's data. models.dev can't say these; most were checked live.
- `models/<id>.json`, a ProviderData generated from models.dev by `scripts/generate_catalog.py`:
  what each model supports. Never edited by hand: regenerate it, and correct it in the YAML.
"""

from typing import Literal

from pydantic import Field, HttpUrl, JsonValue, field_validator

from otter_core.config import BaseConfig
from otter_model_stream.conversation import Protocol

__all__ = [
    "RESERVED_ARGUMENTS",
    "THINKING_LEVELS",
    "BudgetTokens",
    "ModelEntry",
    "ModelInfo",
    "ModelLimits",
    "ModelProtocol",
    "ProtocolSettings",
    "ProviderConfig",
    "ProviderData",
    "ProviderInfo",
    "ThinkingLevel",
    "ThinkingOption",
    "ThinkingSettings",
    "ToggleSettings",
]

ThinkingLevel = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
THINKING_LEVELS: tuple[ThinkingLevel, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
"""The shared thinking scale, least to most. The same words models.dev uses for effort values."""

JsonObject = dict[str, JsonValue]

RESERVED_ARGUMENTS = frozenset({"base_url", "api_key", "model"})
"""Streamer arguments the catalog always sets itself: the URL, the catalog's key and the model id."""


def no_reserved_arguments(arguments: JsonObject) -> JsonObject:
    """Refuse the streamer arguments the catalog sets itself."""
    if reserved := sorted(RESERVED_ARGUMENTS & arguments.keys()):
        raise ValueError(
            f"{', '.join(reserved)} can't be set here: the catalog sets the URL (a protocol's base_url), the API "
            "key (the catalog's api_keys) and the model id"
        )
    return arguments


# --- Generated from models.dev -------------------------------------------------------------


class ThinkingOption(BaseConfig):
    """A thinking option, in models.dev's `reasoning_options` shape. Kinds the catalog doesn't know
    are kept, and reported when a thinking level is resolved."""

    type: str = Field(min_length=1, description="The kind: effort, toggle, budget_tokens or another.")
    values: list[str] = Field(default_factory=list, description="For effort: the values offered.")
    min: int | None = Field(default=None, ge=1, description="For budget_tokens: the smallest budget.")
    max: int | None = Field(default=None, ge=1, description="For budget_tokens: the largest budget.")


class ModelLimits(BaseConfig):
    context: int | None = Field(default=None, ge=1, description="Context window, in tokens.")
    output: int | None = Field(default=None, ge=1, description="Most tokens one turn can generate.")


class ModelProtocol(BaseConfig):
    """A model's own protocol or URL, when it differs from its provider's."""

    npm: str | None = Field(default=None, description="The model's own models.dev npm package (its protocol).")
    api: str | None = Field(default=None, description="The model's own API URL.")


class ModelInfo(BaseConfig):
    """One model, as models.dev describes it, trimmed to what the catalog reads."""

    id: str = Field(min_length=1, description="The model id, as the provider's API takes it.")
    name: str = Field(default="", description="Display name.")
    family: str | None = Field(default=None, description="Model family.")
    reasoning: bool = Field(default=False, description="Whether the model reasons.")
    reasoning_options: list[ThinkingOption] = Field(default_factory=list, description="Its thinking options.")
    tool_call: bool = Field(default=False, description="Whether it can call tools.")
    limit: ModelLimits = Field(default_factory=ModelLimits, description="Token limits.")
    status: str | None = Field(default=None, description="e.g. deprecated.")
    release_date: str | None = Field(default=None, description="Release date.")
    last_updated: str | None = Field(default=None, description="When models.dev last updated it.")
    provider: ModelProtocol | None = Field(default=None, description="The model's own protocol or URL.")


class ProviderInfo(BaseConfig):
    """One provider, as models.dev describes it."""

    id: str = Field(min_length=1, description="The provider id.")
    name: str = Field(default="", description="Display name.")
    npm: str = Field(default="", description="The models.dev npm package: the protocol its models use by default.")
    api: str | None = Field(default=None, description="The API URL for that protocol.")
    doc: str | None = Field(default=None, description="Documentation URL.")


class ProviderData(BaseConfig):
    """A generated `models/<id>.json`: models.dev's entry for one provider."""

    source: str = Field(description="Where it was generated from.")
    provider: ProviderInfo = Field(description="The provider.")
    models: dict[str, ModelInfo] = Field(description="Its models, by id.")


# --- Written by hand -------------------------------------------------------------------------


class ToggleSettings(BaseConfig):
    """How to turn thinking on and off, for models whose options include `toggle`."""

    enable: JsonObject = Field(description="Merged into the streamer's arguments to turn thinking on.")
    disable: JsonObject = Field(description="Merged into the streamer's arguments to turn thinking off.")


class ThinkingSettings(BaseConfig):
    """How one protocol is asked for each kind of thinking option. Each is a patch merged into the
    streamer's arguments. A kind left unset is never sent, so models that only offer that kind get
    no thinking settings from the catalog."""

    effort: JsonObject | None = Field(
        default=None,
        description=(
            "For `effort` options; the string ${effort} is replaced by the chosen value. In any of "
            "these patches, ${budget} is replaced by the level's token budget."
        ),
    )
    toggle: ToggleSettings | None = Field(default=None, description="For `toggle` options.")
    budget_tokens: JsonObject | None = Field(
        default=None,
        description="For `budget_tokens` options; the string ${budget} is replaced by the chosen budget.",
    )


class ProtocolSettings(BaseConfig):
    """How to use a provider over one protocol."""

    base_url: HttpUrl | None = Field(
        default=None, description="The API URL; omit to use the one models.dev gives for this protocol."
    )
    settings: JsonObject = Field(
        default_factory=dict,
        description=(
            "The protocol streamer's arguments every model starts from (timeout, max_tokens, ...), by "
            "the streamer factory's own names; not base_url, api_key or model, which the catalog sets."
        ),
    )
    thinking: ThinkingSettings | None = Field(default=None, description="How each kind of thinking option is sent.")
    thinking_options: list[ThinkingOption] = Field(
        default_factory=list,
        description=(
            "Thinking options this endpoint adds to every model's own; one here replaces a model's "
            "option of the same type."
        ),
    )

    _check_settings = field_validator("settings")(no_reserved_arguments)


class ModelEntry(BaseConfig):
    """Corrections to a model models.dev lists, or a model it doesn't, in models.dev's field names.
    Only the fields given change; a new model needs at least its name."""

    name: str | None = Field(default=None, description="Display name.")
    family: str | None = Field(default=None, description="Model family.")
    reasoning: bool | None = Field(default=None, description="Whether the model reasons.")
    reasoning_options: list[ThinkingOption] | None = Field(default=None, description="Its thinking options.")
    tool_call: bool | None = Field(default=None, description="Whether it can call tools.")
    limit: ModelLimits | None = Field(default=None, description="Token limits.")
    status: str | None = Field(default=None, description="e.g. deprecated.")
    provider: ModelProtocol | None = Field(default=None, description="The model's own protocol or URL.")


class ProviderConfig(BaseConfig):
    """A `providers/<id>.yaml`: how to use one provider."""

    protocols: dict[Protocol, ProtocolSettings] = Field(
        min_length=1, description="The protocols this provider speaks, each with its own settings."
    )
    models: dict[str, ModelEntry] = Field(
        default_factory=dict, description="By model id: corrections to models.dev's data, or models it lacks."
    )


class BudgetTokens(BaseConfig):
    """The token budget for each level of the shared scale, for models whose thinking is a budget;
    clamped to the model's own range and below the streamer's max_tokens."""

    minimal: int = Field(default=1024, ge=1, description="Budget for thinking: minimal.")
    low: int = Field(default=2048, ge=1, description="Budget for thinking: low.")
    medium: int = Field(default=8192, ge=1, description="Budget for thinking: medium.")
    high: int = Field(default=16384, ge=1, description="Budget for thinking: high.")
    xhigh: int = Field(default=32768, ge=1, description="Budget for thinking: xhigh.")
    max: int = Field(default=65536, ge=1, description="Budget for thinking: max.")

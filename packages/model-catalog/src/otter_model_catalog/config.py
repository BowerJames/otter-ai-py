"""The package's input contract: provider settings, the local catalog file, and catalog streams.

models.dev says what each model supports; a ProviderConfig says how to use a provider, with one
section per protocol it speaks. Built-in ProviderConfigs ship in providers/<provider id>.yaml. A
local CatalogFile (a catalog component) can change them, add providers, and add or correct
models. A CatalogModelConfig (a model component) picks a provider, model, protocol and thinking
level; a CatalogStreamConfig names one and holds a turn's conversation, in model-stream's
neutral shape.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, HttpUrl, JsonValue, StringConstraints, field_validator, model_validator

from otter_core.config import ENV_REFERENCE_PATTERN, BaseConfig
from otter_model_stream.config import (
    AssistantMessage,
    Caching,
    Protocol,
    Tool,
    ToolMessage,
    UserMessage,
    check_conversation,
)

__all__ = [
    "THINKING_LEVELS",
    "BudgetTokens",
    "CatalogFile",
    "CatalogModelConfig",
    "CatalogStreamConfig",
    "ClientSettings",
    "ModelEntry",
    "ProtocolSettings",
    "ProviderConfig",
    "ProviderOverride",
    "StreamOverrides",
    "ThinkingOption",
    "ThinkingSettings",
    "ToggleSettings",
]

ThinkingLevel = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
THINKING_LEVELS: tuple[ThinkingLevel, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
"""The shared thinking scale, least to most. The same words models.dev uses for effort values."""

EnvReference = Annotated[str, StringConstraints(pattern=ENV_REFERENCE_PATTERN)]
"""An environment variable reference like ${ZAI_CODING_API_KEY}, resolved only when a stream for
that provider is built, so an unset key only matters for the provider that needs it."""

JsonObject = dict[str, JsonValue]

RESERVED_REQUEST_KEYS = frozenset({"model", "messages", "tools", "system", "cache_control"})
"""Request keys the catalog and the stream call provide, in any protocol."""


def _no_reserved_keys(request: JsonObject | None) -> JsonObject | None:
    if request is not None and (reserved := sorted(RESERVED_REQUEST_KEYS & request.keys())):
        raise ValueError(
            f"{', '.join(reserved)} cannot be set here: the catalog and the stream call provide them "
            "(use system_message, messages, tools and caching)"
        )
    return request


# --- Provider settings ---------------------------------------------------------------------


class ClientSettings(BaseConfig):
    """Client settings other than base_url and api_key, for any protocol."""

    timeout: float | None = Field(default=None, gt=0, description="Request timeout in seconds.")
    max_retries: int | None = Field(default=None, ge=0, description="Retries on connection errors, 429 and 5xx.")


class ToggleSettings(BaseConfig):
    """How to turn thinking on and off, for models whose options include `toggle`."""

    enable: JsonObject = Field(description="Merged into the request to turn thinking on.")
    disable: JsonObject = Field(description="Merged into the request to turn thinking off.")


class ThinkingSettings(BaseConfig):
    """How one protocol is asked for each kind of thinking option. Each is a patch merged into
    the request. A kind left unset is never sent, so models that only offer that kind get no
    thinking settings from the catalog."""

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


class ThinkingOption(BaseConfig):
    """A thinking option, in models.dev's `reasoning_options` shape."""

    type: Literal["effort", "toggle", "budget_tokens"] = Field(description="The kind of option.")
    values: list[str] = Field(default_factory=list, description="For effort: the values offered.")
    min: int | None = Field(default=None, ge=1, description="For budget_tokens: the smallest budget.")
    max: int | None = Field(default=None, ge=1, description="For budget_tokens: the largest budget.")


class ProtocolSettings(BaseConfig):
    """How to use a provider over one protocol. Every field is optional, so the same model
    serves a local file that changes just one setting."""

    api_key: EnvReference | None = Field(
        default=None, description="API key reference, if it differs from the provider's."
    )
    base_url: HttpUrl | None = Field(
        default=None, description="The API URL; omit to use the one models.dev gives for this protocol."
    )
    client: ClientSettings | None = Field(default=None, description="Client settings.")
    request: JsonObject | None = Field(
        default=None, description="The protocol's request settings every stream starts from."
    )
    thinking: ThinkingSettings | None = Field(default=None, description="How each kind of thinking option is sent.")
    thinking_options: list[ThinkingOption] | None = Field(
        default=None,
        description=(
            "Thinking options this endpoint adds to every model's models.dev options; one here "
            "replaces a models.dev option of the same type."
        ),
    )
    caching: Caching | None = Field(default=None, description="Default cache breakpoints (anthropic-messages only).")

    _check_request = field_validator("request")(_no_reserved_keys)


def _caching_only_for_anthropic(protocols: dict[Protocol, ProtocolSettings]) -> None:
    for protocol, settings in protocols.items():
        if settings.caching is not None and protocol != "anthropic-messages":
            raise ValueError(f"protocols.{protocol}: caching applies to anthropic-messages only")


class ProviderConfig(BaseConfig):
    """How to use one provider. Built-in ones live in providers/<provider id>.yaml."""

    api_key: EnvReference | None = Field(
        default=None, description="API key reference shared by every protocol, e.g. ${ZAI_API_KEY}."
    )
    protocols: dict[Protocol, ProtocolSettings] = Field(
        min_length=1, description="The protocols this provider speaks, each with its own settings."
    )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        _caching_only_for_anthropic(self.protocols)
        if missing := sorted(p for p, s in self.protocols.items() if s.api_key is None and self.api_key is None):
            raise ValueError(f"no api_key for {', '.join(missing)}: set it for the provider or the protocol")
        return self


class ProviderOverride(BaseConfig):
    """Local changes to one provider: set fields replace the built-in ones, and mappings merge
    key by key. For a provider with no built-in settings, give its full settings."""

    api_key: EnvReference | None = Field(default=None, description="API key reference.")
    protocols: dict[Protocol, ProtocolSettings] = Field(
        default_factory=dict, description="Changes to merge into each protocol's settings, or new protocols."
    )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        _caching_only_for_anthropic(self.protocols)
        return self


class ModelLimits(BaseConfig):
    context: int | None = Field(default=None, ge=1, description="Context window, in tokens.")
    output: int | None = Field(default=None, ge=1, description="Most tokens one turn can generate.")


class ModelProtocol(BaseConfig):
    npm: str | None = Field(default=None, description="The model's own models.dev npm package (its protocol).")
    api: str | None = Field(default=None, description="The model's own API URL.")


class ModelEntry(BaseConfig):
    """A model to add, or corrections to one models.dev lists, in models.dev's field names.
    Only the fields given change."""

    name: str | None = Field(default=None, description="Display name.")
    reasoning: bool | None = Field(default=None, description="Whether the model reasons.")
    reasoning_options: list[ThinkingOption] | None = Field(default=None, description="Its thinking options.")
    tool_call: bool | None = Field(default=None, description="Whether it can call tools.")
    limit: ModelLimits | None = Field(default=None, description="Token limits.")
    status: str | None = Field(default=None, description="e.g. deprecated.")
    provider: ModelProtocol | None = Field(default=None, description="The model's own protocol or URL.")


class BudgetTokens(BaseConfig):
    """The token budget for each level of the shared scale, for models whose thinking is a
    budget; clamped to the model's own range and below the request's max_tokens."""

    minimal: int = Field(default=1024, ge=1, description="Budget for thinking: minimal.")
    low: int = Field(default=2048, ge=1, description="Budget for thinking: low.")
    medium: int = Field(default=8192, ge=1, description="Budget for thinking: medium.")
    high: int = Field(default=16384, ge=1, description="Budget for thinking: high.")
    xhigh: int = Field(default=32768, ge=1, description="Budget for thinking: xhigh.")
    max: int = Field(default=65536, ge=1, description="Budget for thinking: max.")


class CatalogFile(BaseConfig):
    """A local catalog file, applied over the built-in providers and models.dev."""

    providers: dict[str, ProviderOverride] = Field(
        default_factory=dict, description="By provider id: changes to merge, or a new provider."
    )
    models: dict[str, dict[str, ModelEntry]] = Field(
        default_factory=dict, description="By provider id, then model id: models to add or correct."
    )
    budget_tokens: BudgetTokens = Field(
        default_factory=BudgetTokens, description="Token budgets for the shared scale."
    )


# --- Catalog streams -----------------------------------------------------------------------


class StreamOverrides(BaseConfig):
    """Settings applied last, over the provider's and the thinking level's."""

    client: JsonObject = Field(default_factory=dict, description="Merged into the protocol's client settings.")
    request: JsonObject = Field(default_factory=dict, description="Merged into the protocol's request settings.")
    caching: Caching | None = Field(default=None, description="Replaces the provider's cache breakpoints.")

    _check_request = field_validator("request")(_no_reserved_keys)


ConversationMessage = Annotated[UserMessage | AssistantMessage | ToolMessage, Field(discriminator="role")]


class CatalogModelConfig(BaseConfig):
    """A model component: which model to build from the catalog. Building it layers the
    provider's settings, the protocol, the thinking level and the overrides into a model that
    streams any conversation. local/components/model-catalog/model/<name>.yaml holds one."""

    catalog: Annotated[str, Field(min_length=1)] | CatalogFile | None = Field(
        default=None,
        description=(
            "A catalog component applied over the built-ins: its name (in "
            "local/components/model-catalog/catalog/) or path, or the catalog written inline. "
            "Omit for the built-ins alone."
        ),
    )
    provider: str = Field(min_length=1, description="Provider id, e.g. zai-coding-plan.")
    model: str = Field(min_length=1, description="Model id, e.g. glm-5.4.")
    protocol: Protocol | None = Field(
        default=None, description="The protocol to use; omit for the one models.dev gives the model."
    )
    thinking: ThinkingLevel | None = Field(
        default=None,
        description="Thinking level, mapped to the nearest the model supports. Omit to send nothing.",
    )
    overrides: StreamOverrides = Field(default_factory=StreamOverrides, description="Settings applied last.")


class CatalogStreamConfig(BaseConfig):
    """Configuration for `otter model-catalog stream`: which model, plus one turn's conversation."""

    model: Annotated[str, Field(min_length=1)] | CatalogModelConfig = Field(
        description=(
            "The model: a model component's name (in local/components/model-catalog/model/) or path, "
            "or its fields written inline."
        )
    )
    system_message: str | None = Field(default=None, min_length=1, description="Instructions for the model.")
    tools: list[Tool] = Field(default_factory=list, description="Tools the model may call.")
    messages: list[ConversationMessage] = Field(
        default_factory=list, description="The conversation: user, assistant and tool messages, oldest first."
    )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.system_message is None and not self.messages:
            raise ValueError("give a system_message, messages, or both")
        check_conversation(self.messages, self.tools)
        return self

"""The package's input contract: provider settings, local overrides and catalog stream configs.

models.dev says what each model supports; a ProviderConfig says how to ask a provider for it.
Built-in ProviderConfigs ship in providers/<provider id>.yaml; a local ProvidersConfig can
change them or add providers. A CatalogStreamConfig picks a provider, model and thinking level,
and holds the three arguments of the stream function the catalog builds.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, HttpUrl, JsonValue, StringConstraints, field_validator, model_validator

from otter_chat_completions.config import AssistantMessage, Tool, ToolMessage, UserMessage
from otter_core.config import ENV_REFERENCE_PATTERN, BaseConfig

__all__ = [
    "THINKING_LEVELS",
    "BudgetTokens",
    "CatalogStreamConfig",
    "ClientSettings",
    "ProviderConfig",
    "ProviderOverride",
    "ProvidersConfig",
    "StreamOverrides",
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

_RESERVED_REQUEST_KEYS = frozenset({"model", "messages", "tools"})


def _no_reserved_keys(request: JsonObject | None) -> JsonObject | None:
    if request is not None and (reserved := sorted(_RESERVED_REQUEST_KEYS & request.keys())):
        raise ValueError(f"{', '.join(reserved)} cannot be set here: the catalog and the stream call provide them")
    return request


# --- Provider settings ---------------------------------------------------------------------


class ClientSettings(BaseConfig):
    """chat-completions ClientConfig settings other than base_url and api_key."""

    timeout: float | None = Field(default=None, gt=0, description="Request timeout in seconds.")
    max_retries: int | None = Field(default=None, ge=0, description="Retries on connection errors, 429 and 5xx.")


class ToggleSettings(BaseConfig):
    """How to turn thinking on and off, for models whose models.dev options include `toggle`."""

    enable: JsonObject = Field(description="Merged into request.extra_body to turn thinking on.")
    disable: JsonObject = Field(description="Merged into request.extra_body to turn thinking off.")


class ThinkingSettings(BaseConfig):
    """How a provider is asked for each kind of models.dev reasoning option. A kind left unset is
    never sent, so models that only offer that kind get no thinking settings from the catalog."""

    effort: Literal["reasoning_effort"] | JsonObject | None = Field(
        default=None,
        description=(
            "For `effort` options: `reasoning_effort` sends request.reasoning_effort; a mapping is "
            "merged into request.extra_body with the string ${effort} replaced by the chosen value."
        ),
    )
    toggle: ToggleSettings | None = Field(default=None, description="For `toggle` options.")
    budget_tokens: JsonObject | None = Field(
        default=None,
        description=(
            "For `budget_tokens` options: merged into request.extra_body with the string ${budget} "
            "replaced by the chosen token budget."
        ),
    )


class ProviderConfig(BaseConfig):
    """How to use one models.dev provider. Built-in ones live in providers/<provider id>.yaml."""

    api_key: EnvReference = Field(description="API key, as an environment variable reference like ${ZAI_API_KEY}.")
    base_url: HttpUrl | None = Field(default=None, description="Replaces the API URL models.dev gives.")
    system_role: Literal["system", "developer"] = Field(
        default="system", description="The role the stream's system_message is sent as."
    )
    client: ClientSettings = Field(default_factory=ClientSettings, description="Client settings.")
    request: JsonObject = Field(
        default_factory=dict,
        description="chat-completions request settings every stream for this provider starts from.",
    )
    thinking: ThinkingSettings = Field(
        default_factory=ThinkingSettings, description="How each kind of thinking option is sent."
    )

    _check_request = field_validator("request")(_no_reserved_keys)


class ProviderOverride(BaseConfig):
    """Local changes to one provider: set fields replace the built-in ones, and mappings
    (client, request, thinking) are merged key by key. For a provider with no built-in
    settings, give at least api_key."""

    api_key: EnvReference | None = Field(default=None, description="API key reference.")
    base_url: HttpUrl | None = Field(default=None, description="Replaces the API URL.")
    system_role: Literal["system", "developer"] | None = Field(default=None, description="Role for system_message.")
    client: ClientSettings | None = Field(default=None, description="Client settings to merge.")
    request: JsonObject | None = Field(default=None, description="Request settings to merge.")
    thinking: ThinkingSettings | None = Field(default=None, description="Thinking settings to merge.")

    _check_request = field_validator("request")(_no_reserved_keys)


class BudgetTokens(BaseConfig):
    """The token budget for each level of the shared scale, for models whose thinking is a
    budget; clamped to the model's own min and max."""

    minimal: int = Field(default=1024, ge=1, description="Budget for thinking: minimal.")
    low: int = Field(default=2048, ge=1, description="Budget for thinking: low.")
    medium: int = Field(default=8192, ge=1, description="Budget for thinking: medium.")
    high: int = Field(default=16384, ge=1, description="Budget for thinking: high.")
    xhigh: int = Field(default=32768, ge=1, description="Budget for thinking: xhigh.")
    max: int = Field(default=65536, ge=1, description="Budget for thinking: max.")


class ProvidersConfig(BaseConfig):
    """A local providers file: changes to the built-in providers, and new ones to try."""

    providers: dict[str, ProviderOverride] = Field(
        default_factory=dict, description="By models.dev provider id: changes to merge, or a new provider."
    )
    budget_tokens: BudgetTokens = Field(
        default_factory=BudgetTokens, description="Token budgets for the shared scale."
    )


# --- Catalog streams -----------------------------------------------------------------------


class StreamOverrides(BaseConfig):
    """Settings applied last, over the provider's and the thinking level's."""

    client: JsonObject = Field(default_factory=dict, description="Merged into the chat-completions client settings.")
    request: JsonObject = Field(
        default_factory=dict, description="Merged into the chat-completions request settings."
    )

    _check_request = field_validator("request")(_no_reserved_keys)


ConversationMessage = Annotated[UserMessage | AssistantMessage | ToolMessage, Field(discriminator="role")]


class CatalogStreamConfig(BaseConfig):
    """Configuration for `otter chat-completions-catalog stream`: which stream to build, then
    the stream function's three arguments."""

    providers: str | None = Field(
        default=None,
        description=(
            "A local providers file applied over the built-in providers: a name in "
            "local/chat-completions-catalog/providers/, or a path. Omit for the built-ins alone."
        ),
    )
    provider: str = Field(min_length=1, description="models.dev provider id, e.g. zai-coding-plan.")
    model: str = Field(min_length=1, description="models.dev model id, e.g. glm-5.4.")
    thinking: ThinkingLevel | None = Field(
        default=None,
        description="Thinking level, mapped to the nearest the model supports. Omit to send nothing.",
    )
    overrides: StreamOverrides = Field(default_factory=StreamOverrides, description="Settings applied last.")
    system_message: str | None = Field(default=None, min_length=1, description="Instructions for the model.")
    messages: list[ConversationMessage] = Field(
        default_factory=list, description="The conversation: user, assistant and tool messages, oldest first."
    )
    tools: list[Tool] = Field(default_factory=list, description="Tools the model may call.")

    @model_validator(mode="after")
    def _has_something_to_send(self) -> Self:
        if self.system_message is None and not self.messages:
            raise ValueError("give a system_message, messages, or both")
        return self

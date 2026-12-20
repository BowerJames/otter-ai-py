"""The catalog: models chosen by provider, model, protocol and thinking level. Async and CLI-free.

    catalog = Catalog(shipped_providers(), api_keys={"zai-coding-plan": SecretStr(...)})
    model = catalog.model("zai-coding-plan", "glm-5.4", thinking="low")   # a neutral model
    async with aclosing(model(system_message="...", messages=[...], tools=[...])) as events:
        async for event in events:                                         # model-stream's events
            ...
    await model.aclose()

As components:

    factory: otter_model_catalog:catalog
    config:
      api_keys: {zai-coding-plan: !secret ZAI_CODING_PLAN_API_KEY}

    factory: otter_model_catalog:model
    config:
      catalog: !ref model_catalog:catalog:zai
      provider: zai-coding-plan
      model: glm-5.4
      thinking: low                     # optional; protocol and overrides are too

A choice becomes the protocol package's own streamer, with the provider's settings for that
protocol, then the thinking level's, then `overrides`, made a model by model-stream's
neutral_streamer. Acting on a catalog shows what it would build without building it
(`call: resolve`), or lists a provider's models (`call: models`).

Without an explicit protocol, the catalog uses the one models.dev gives the model (from its `npm`
package), or the provider's only configured protocol. Everything the catalog knows ships with the
package (see config.py): nothing is read from the network, the working folder or the environment.
"""

import copy
import difflib
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import Field, JsonValue, SecretStr, ValidationError, validate_call

from otter_anthropic_messages.service import anthropic_messages_streamer
from otter_chat_completions.service import chat_completions_streamer
from otter_core.config import load_config
from otter_core.errors import OtterError
from otter_model_catalog.config import (
    THINKING_LEVELS,
    BudgetTokens,
    JsonObject,
    ModelInfo,
    ProviderConfig,
    ProviderData,
    ProviderInfo,
    ThinkingLevel,
    ThinkingOption,
    ThinkingSettings,
    no_reserved_arguments,
)
from otter_model_catalog.events import ModelSummary, Resolution, ThinkingChoice
from otter_model_stream.conversation import PROTOCOLS, Protocol
from otter_model_stream.service import NeutralStreamer, ProtocolStreamer, neutral_streamer

__all__ = [
    "MODELS_DIR",
    "PROVIDERS_DIR",
    "SOURCE_URL",
    "Catalog",
    "CatalogError",
    "Provider",
    "catalog",
    "model",
    "provider_data",
    "resolve_thinking",
    "shipped_providers",
]

SOURCE_URL = "https://models.dev/api.json"
PROVIDERS_DIR = Path(__file__).parent / "providers"
"""Hand-written provider settings: providers/<id>.yaml."""
MODELS_DIR = Path(__file__).parent / "models"
"""Data generated from models.dev: models/<id>.json."""
NPM_PROTOCOLS: dict[str, Protocol] = {
    "@ai-sdk/openai-compatible": "chat-completions",
    "@ai-sdk/openai": "chat-completions",
    "@openrouter/ai-sdk-provider": "chat-completions",
    "@ai-sdk/anthropic": "anthropic-messages",
}
"""models.dev `npm` packages, by the protocol their providers speak."""
ANTHROPIC_API = "https://api.anthropic.com"
"""Anthropic's own API, which models.dev leaves out (the SDKs' default)."""
MASKED = "**********"

STREAMERS: dict[Protocol, tuple[str, Callable[..., ProtocolStreamer]]] = {
    "chat-completions": (
        "otter_chat_completions:chat_completions_streamer",
        validate_call(chat_completions_streamer),
    ),
    "anthropic-messages": (
        "otter_anthropic_messages:anthropic_messages_streamer",
        validate_call(anthropic_messages_streamer),
    ),
}
"""Each protocol's streamer factory, by the name a component gives it, checking its arguments
against its signature as otter-dev does."""


class CatalogError(OtterError):
    """The catalog can't build what was asked: an unknown provider, model or protocol, a missing
    API key, settings that don't validate, or shipped data that doesn't fit together."""


# --- The shipped data ------------------------------------------------------------------------


@dataclass(frozen=True)
class Provider:
    """One provider: its hand-written settings and its data generated from models.dev."""

    id: str
    config: ProviderConfig
    data: ProviderData


def shipped_providers(providers_dir: Path = PROVIDERS_DIR, models_dir: Path = MODELS_DIR) -> dict[str, Provider]:
    """The providers that ship with the package, by id: each providers/<id>.yaml with its
    generated models/<id>.json."""
    configs = {path.stem: path for path in sorted(providers_dir.glob("*.yaml"))}
    generated = {path.stem: path for path in sorted(models_dir.glob("*.json"))}
    if missing := sorted(configs.keys() - generated.keys()):
        raise CatalogError(
            f"no generated data for {', '.join(missing)}: run scripts/generate_catalog.py to write models/<id>.json"
        )
    if orphans := sorted(generated.keys() - configs.keys()):
        raise CatalogError(f"generated data without provider settings: {', '.join(orphans)} (add providers/<id>.yaml)")
    providers: dict[str, Provider] = {}
    for provider_id, path in configs.items():
        try:
            data = ProviderData.model_validate_json(generated[provider_id].read_bytes())
        except ValidationError as exc:
            raise CatalogError(f"{generated[provider_id]} is not valid generated data: {exc}") from exc
        if data.provider.id != provider_id:
            raise CatalogError(f"{generated[provider_id]} holds provider {data.provider.id!r}, not {provider_id!r}")
        providers[provider_id] = Provider(provider_id, load_config(path, ProviderConfig), data)
    return providers


def provider_data(models_dev: Mapping[str, object], provider_id: str, *, source: str = SOURCE_URL) -> ProviderData:
    """models.dev's entry for `provider_id` (the whole of models.dev's api.json is `models_dev`),
    trimmed to the fields the catalog reads: what scripts/generate_catalog.py writes."""
    raw = models_dev.get(provider_id)
    if not isinstance(raw, dict):
        raise CatalogError(f"models.dev has no provider {provider_id!r}{_did_you_mean(provider_id, models_dev)}")
    raw_models = raw.get("models")
    models: dict[str, ModelInfo] = {}
    for model_id, entry in sorted(raw_models.items() if isinstance(raw_models, dict) else []):
        if not isinstance(entry, dict):
            continue
        picked = _pick(entry, ModelInfo.model_fields)
        picked["id"] = model_id
        options = entry.get("reasoning_options")
        picked["reasoning_options"] = [
            _pick(option, ThinkingOption.model_fields) for option in options or [] if isinstance(option, dict)
        ]
        for key, fields in (("limit", ("context", "output")), ("provider", ("npm", "api"))):
            value = entry.get(key)
            picked[key] = _pick(value, fields) if isinstance(value, dict) else None
        try:
            models[model_id] = ModelInfo.model_validate(picked)
        except ValidationError as exc:
            raise CatalogError(f"models.dev's {provider_id}/{model_id} doesn't fit the catalog: {exc}") from exc
    provider = ProviderInfo.model_validate({**_pick(raw, ProviderInfo.model_fields), "id": provider_id})
    return ProviderData(source=source, provider=provider, models=models)


def _pick(raw: Mapping[str, object], fields: Collection[str]) -> dict[str, object]:
    return {key: value for key, value in raw.items() if key in fields and value is not None}


# --- The catalog ---------------------------------------------------------------------------


class Catalog:
    """Providers and their models, and the API keys to use them with. Built by catalog()."""

    def __init__(
        self,
        providers: Mapping[str, Provider],
        *,
        api_keys: Mapping[str, SecretStr] | None = None,
        budgets: BudgetTokens | None = None,
    ) -> None:
        api_keys = dict(api_keys or {})
        if unknown := sorted(api_keys.keys() - providers.keys()):
            known = ", ".join(sorted(providers)) or "none"
            raise CatalogError(f"api_keys names providers the catalog doesn't know: {', '.join(unknown)} (known: {known})")
        self._providers = dict(providers)
        self._api_keys = api_keys
        self.budgets = budgets or BudgetTokens()

    @property
    def provider_ids(self) -> list[str]:
        """The providers the catalog knows."""
        return sorted(self._providers)

    def provider(self, provider_id: str) -> Provider:
        provider = self._providers.get(provider_id)
        if provider is None:
            known = ", ".join(self.provider_ids) or "none"
            raise CatalogError(
                f"no provider {provider_id!r} in the catalog (known: {known})"
                f"{_did_you_mean(provider_id, self._providers)}"
            )
        return provider

    def model_info(self, provider_id: str, model_id: str) -> ModelInfo:
        """A model as models.dev describes it, with the provider file's corrections applied."""
        provider = self.provider(provider_id)
        generated = provider.data.models.get(model_id)
        entry = provider.config.models.get(model_id)
        if generated is None and entry is None:
            known = provider.data.models.keys() | provider.config.models.keys()
            raise CatalogError(f"no model {model_id!r} for {provider_id}{_did_you_mean(model_id, known)}")
        if entry is None:
            assert generated is not None
            return generated
        base: JsonObject = generated.model_dump(mode="json") if generated is not None else {"id": model_id}
        return ModelInfo.model_validate(_deep_merge(base, entry.model_dump(mode="json", exclude_none=True)))

    def model_source(self, provider_id: str, model_id: str) -> str:
        """Where a model's data came from: models.dev, the provider file, or both."""
        provider = self.provider(provider_id)
        in_generated = model_id in provider.data.models
        if model_id not in provider.config.models:
            return "models.dev"
        return "models.dev, corrected by the provider file" if in_generated else "the provider file"

    def models(self, provider: str, include_deprecated: bool = False) -> list[ModelSummary]:
        """`provider`'s models, by id: what each supports and where its data came from."""
        found = self.provider(provider)
        configured = [protocol for protocol in PROTOCOLS if protocol in found.config.protocols]
        summaries: list[ModelSummary] = []
        for model_id in sorted(found.data.models.keys() | found.config.models.keys()):
            info = self.model_info(provider, model_id)
            if info.status == "deprecated" and not include_deprecated:
                continue
            try:
                default: str | None = self.choose_protocol(provider, model_id)[0]
            except CatalogError:
                default = None
            summaries.append(
                ModelSummary(
                    provider=provider,
                    id=model_id,
                    name=info.name,
                    source=self.model_source(provider, model_id),
                    protocol=default,
                    protocols=list(configured),
                    reasoning=info.reasoning,
                    thinking_options=[option.model_dump(mode="json", exclude_defaults=True) for option in info.reasoning_options],
                    tool_call=info.tool_call,
                    context=info.limit.context,
                    output=info.limit.output,
                    deprecated=info.status == "deprecated",
                )
            )
        return summaries

    def native_protocol(self, provider_id: str, model_id: str) -> Protocol | None:
        """The protocol models.dev gives the model: its own npm package, else its provider's."""
        info = self.provider(provider_id).data.provider
        model = self.model_info(provider_id, model_id)
        npm = (model.provider.npm if model.provider else None) or info.npm
        return NPM_PROTOCOLS.get(npm)

    def choose_protocol(self, provider_id: str, model_id: str, requested: Protocol | None = None) -> tuple[Protocol, str]:
        """The protocol to use for a model, and why: asked for, models.dev's, or the only one configured."""
        configured = self.provider(provider_id).config.protocols
        names = ", ".join(protocol for protocol in PROTOCOLS if protocol in configured)
        if requested is not None:
            if requested not in configured:
                raise CatalogError(f"{provider_id} has no settings for {requested} (configured: {names})")
            return requested, "asked for"
        native = self.native_protocol(provider_id, model_id)
        if native is not None and native in configured:
            return native, "models.dev"
        if len(configured) == 1:
            [only] = configured
            return only, f"the only protocol configured for {provider_id}"
        given = f"models.dev gives {native}" if native else "models.dev gives no protocol we support"
        raise CatalogError(f"{provider_id}/{model_id}: {given}; choose a protocol (configured: {names})")

    def thinking_options(self, provider_id: str, model_id: str, protocol: Protocol) -> tuple[bool, list[ThinkingOption]]:
        """Whether the model reasons over `protocol`, and its thinking options: its own, with the
        protocol settings' own `thinking_options` replacing any of the same type."""
        model = self.model_info(provider_id, model_id)
        added = self.provider(provider_id).config.protocols[protocol].thinking_options
        options = {option.type: option for option in model.reasoning_options}
        options.update({option.type: option for option in added})
        return model.reasoning or bool(added), list(options.values())

    def base_url(self, provider_id: str, model_id: str, protocol: Protocol) -> str:
        """The API URL for a model over `protocol`: the protocol settings' own, else models.dev's."""
        provider = self.provider(provider_id)
        settings = provider.config.protocols[protocol]
        if settings.base_url is not None:
            return str(settings.base_url)
        info = provider.data.provider
        model = self.model_info(provider_id, model_id)
        candidates = [(model.provider.npm, model.provider.api)] if model.provider and model.provider.npm else []
        candidates.append((info.npm, info.api))
        for npm, api in candidates:
            if NPM_PROTOCOLS.get(npm or "") != protocol:
                continue
            if api is None and npm == "@ai-sdk/anthropic":
                api = ANTHROPIC_API
            if api is None:
                break
            if "${" in api:
                raise CatalogError(
                    f"models.dev's URL for {provider_id} has placeholders ({api}); "
                    f"set protocols.{protocol}.base_url in providers/{provider_id}.yaml"
                )
            # models.dev gives the AI SDK's base URL; the Anthropic SDK adds /v1 itself.
            return api.removesuffix("/").removesuffix("/v1") if protocol == "anthropic-messages" else api
        raise CatalogError(
            f"models.dev gives no {protocol} URL for {provider_id}; set protocols.{protocol}.base_url in "
            f"providers/{provider_id}.yaml"
        )

    def resolve(
        self,
        provider: str,
        model: str,
        protocol: Protocol | None = None,
        thinking: ThinkingLevel | None = None,
        overrides: Mapping[str, JsonValue] | None = None,
    ) -> Resolution:
        """What `model` would build for these arguments, without building it: the streamer and its
        arguments in full (the API key masked), the protocol and why, how thinking was mapped."""
        return self._resolve(provider, model, protocol, thinking, overrides)[0]

    def model(
        self,
        provider: str,
        model: str,
        protocol: Protocol | None = None,
        thinking: ThinkingLevel | None = None,
        overrides: Mapping[str, JsonValue] | None = None,
    ) -> NeutralStreamer:
        """`provider`'s `model` as a neutral model: the protocol's streamer, with the provider's
        settings, the thinking level's, then `overrides`. The arguments are checked against the
        streamer factory's signature now, so a mistake fails here."""
        resolution, arguments, chosen = self._resolve(provider, model, protocol, thinking, overrides)
        key = self._api_keys.get(provider)
        if key is None:
            raise CatalogError(
                f"no API key for {provider}: give it in the catalog's api_keys ({provider}: !secret NAME)"
            )
        name, build = STREAMERS[chosen]
        try:
            streamer = build(api_key=key, **arguments)
        except ValidationError as exc:
            raise CatalogError(f"{provider}/{model} over {chosen}: {name}'s arguments are invalid: {exc}") from exc
        return neutral_streamer(streamer)

    def _resolve(
        self,
        provider_id: str,
        model_id: str,
        protocol: Protocol | None,
        thinking: ThinkingLevel | None,
        overrides: Mapping[str, JsonValue] | None,
    ) -> tuple[Resolution, JsonObject, Protocol]:
        try:
            changes = no_reserved_arguments(dict(overrides or {}))
        except ValueError as exc:
            raise CatalogError(f"overrides: {exc}") from exc
        provider = self.provider(provider_id)
        chosen, reason = self.choose_protocol(provider_id, model_id, protocol)
        settings = provider.config.protocols[chosen]
        arguments: JsonObject = {
            "base_url": self.base_url(provider_id, model_id, chosen),
            "model": model_id,
            **copy.deepcopy(settings.settings),
        }
        max_tokens = changes.get("max_tokens", arguments.get("max_tokens"))
        reasons, options = self.thinking_options(provider_id, model_id, chosen)
        patch, choice = resolve_thinking(
            thinking,
            model_id=model_id,
            reasoning=reasons,
            options=options,
            settings=settings.thinking or ThinkingSettings(),
            budgets=self.budgets,
            max_tokens=max_tokens if isinstance(max_tokens, int) else None,
        )
        arguments = _deep_merge(_deep_merge(arguments, patch), changes)
        shown: JsonObject = {
            "base_url": arguments["base_url"],
            "api_key": MASKED if provider_id in self._api_keys else None,
            **{key: value for key, value in arguments.items() if key != "base_url"},
        }
        resolution = Resolution(
            provider=provider_id,
            model=model_id,
            protocol=chosen,
            protocol_reason=reason,
            thinking=choice,
            streamer=STREAMERS[chosen][0],
            arguments=shown,
        )
        return resolution, arguments, chosen


# --- Factories -----------------------------------------------------------------------------


def catalog(
    api_keys: Annotated[
        dict[str, SecretStr],
        Field(description="API keys by provider id, each given with !secret NAME; only providers you'll build models for."),
    ] = {},  # noqa: B006  # validated into a fresh dict for each component
    budget_tokens: Annotated[
        BudgetTokens, Field(description="Token budgets per thinking level, for protocols whose thinking is a budget.")
    ] = BudgetTokens(),
) -> Catalog:
    """The catalog: the providers that ship with the package, and the keys to use them with."""
    return Catalog(shipped_providers(), api_keys=api_keys, budgets=budget_tokens)


def model(
    catalog: Annotated[Catalog, Field(description="The catalog to take the model from (see catalog()).")],
    provider: Annotated[str, Field(min_length=1, description="Provider id, e.g. zai-coding-plan.")],
    model: Annotated[str, Field(min_length=1, description="Model id, e.g. glm-5.4.")],
    protocol: Annotated[
        Protocol | None, Field(description="The protocol to use; omit for the one models.dev gives the model.")
    ] = None,
    thinking: Annotated[
        ThinkingLevel | None,
        Field(description="Thinking level, mapped to the nearest the model supports. Omit to send nothing."),
    ] = None,
    overrides: Annotated[
        dict[str, JsonValue],
        Field(description="Streamer arguments applied last, over the provider's and the thinking level's."),
    ] = {},  # noqa: B006
) -> NeutralStreamer:
    """A model from the catalog: streams one turn of any conversation when called. Its arguments
    are checked now, so a mistake (or a missing key) fails when the component is built."""
    return catalog.model(provider, model, protocol=protocol, thinking=thinking, overrides=overrides)


# --- Thinking ------------------------------------------------------------------------------


def resolve_thinking(
    level: ThinkingLevel | None,
    *,
    model_id: str,
    reasoning: bool,
    options: Sequence[ThinkingOption],
    settings: ThinkingSettings,
    budgets: BudgetTokens,
    max_tokens: int | None = None,
) -> tuple[JsonObject, ThinkingChoice | None]:
    """Map a level on the shared scale to streamer arguments: the nearest effort value (ties round
    up), a toggle, or a token budget, as the model's options and the protocol's settings allow.
    Returns the patch to merge into the arguments and a description of the choice."""
    if level is None:
        return {}, None
    notes: list[str] = []

    def nothing(note: str) -> tuple[JsonObject, ThinkingChoice]:
        return {}, ThinkingChoice(requested=level, applied=None, notes=[*notes, note])

    if not reasoning:
        return nothing(f"{model_id} does not reason; nothing sent")
    by_type = {option.type: option for option in options}
    if not by_type:
        return nothing(f"no thinking options are listed for {model_id}; nothing sent")

    effort = by_type.get("effort") if settings.effort is not None else None
    toggle = by_type.get("toggle") if settings.toggle is not None else None
    budget = by_type.get("budget_tokens") if settings.budget_tokens is not None else None
    for kind in sorted(by_type.keys() - {"effort", "toggle", "budget_tokens"}):
        notes.append(f"unknown thinking option {kind!r} ignored")
    for kind, usable in (("effort", effort), ("toggle", toggle), ("budget_tokens", budget)):
        if kind in by_type and usable is None:
            notes.append(f"the protocol settings have no way to send {kind} thinking")
    effort_values = [value for value in THINKING_LEVELS if effort is not None and value in effort.values]

    patch: JsonObject = {}
    applied: list[str] = []
    budget_level: ThinkingLevel = "minimal" if level == "none" else level

    def budget_for(tokens: int) -> int:
        clamped = tokens
        if budget is not None:
            clamped = max(budget.min or tokens, min(budget.max or tokens, tokens))
            if clamped != tokens:
                notes.append(f"budget {tokens} clamped to {model_id}'s range")
        if max_tokens is not None and clamped >= max_tokens:
            notes.append(f"budget {clamped} lowered below max_tokens {max_tokens}")
            clamped = max_tokens - 1
        return clamped

    def apply(template: JsonObject, label: str, effort_value: ThinkingLevel | None = None) -> None:
        filled: JsonValue = template
        if effort_value is not None:
            filled = _fill(filled, "${effort}", effort_value)
        if _contains(filled, "${budget}"):
            tokens = budget_for(getattr(budgets, budget_level))
            filled = _fill(filled, "${budget}", tokens)
            label = f"budget_tokens: {tokens}" if label == "budget_tokens" else f"{label} (budget {tokens})"
        assert isinstance(filled, dict)
        _merge_into(patch, filled)
        applied.append(label)

    def send_toggle(on: bool) -> None:
        assert settings.toggle is not None
        apply(settings.toggle.enable if on else settings.toggle.disable, "toggle on" if on else "toggle off")

    def send_effort(value: ThinkingLevel) -> None:
        assert settings.effort is not None
        apply(settings.effort, f"effort: {value}", value)

    def send_budget() -> None:
        assert settings.budget_tokens is not None
        apply(settings.budget_tokens, "budget_tokens")

    if level == "none":
        if "none" in effort_values:
            send_effort("none")
        elif toggle is not None:
            send_toggle(False)
        elif effort_values:
            send_effort(effort_values[0])
            notes.append(f"{model_id} can't turn thinking off; used the lowest effort")
        elif budget is not None:
            send_budget()
            notes.append(f"{model_id} can't turn thinking off; used the smallest budget")
    else:
        candidates = [value for value in effort_values if value != "none"]
        if candidates:
            send_effort(_nearest(level, candidates))
        elif budget is not None:
            send_budget()
        elif toggle is not None:
            send_toggle(True)

    if not applied:
        return nothing(f"nothing the protocol settings can send expresses {level!r} for {model_id}")
    return patch, ThinkingChoice(requested=level, applied=" + ".join(applied), notes=notes)


def _nearest(level: ThinkingLevel, candidates: Sequence[ThinkingLevel]) -> ThinkingLevel:
    """The candidate closest to `level` on the shared scale; a tie goes to the higher one."""
    rank = THINKING_LEVELS.index
    return min(candidates, key=lambda value: (abs(rank(value) - rank(level)), -rank(value)))


# --- Helpers -------------------------------------------------------------------------------


def _deep_merge(base: Mapping[str, JsonValue], changes: Mapping[str, JsonValue]) -> JsonObject:
    """`base` with `changes` applied: mappings merge key by key, anything else replaces."""
    merged = copy.deepcopy(dict(base))
    _merge_into(merged, changes)
    return merged


def _merge_into(target: JsonObject, changes: Mapping[str, JsonValue]) -> None:
    for key, value in changes.items():
        current = target.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            _merge_into(current, value)
        else:
            target[key] = copy.deepcopy(value)


def _fill(template: JsonValue, placeholder: str, value: JsonValue) -> JsonValue:
    """`template` with every string equal to `placeholder` replaced by `value`."""
    if template == placeholder:
        return value
    if isinstance(template, dict):
        return {key: _fill(item, placeholder, value) for key, item in template.items()}
    if isinstance(template, list):
        return [_fill(item, placeholder, value) for item in template]
    return template


def _contains(template: JsonValue, placeholder: str) -> bool:
    if template == placeholder:
        return True
    if isinstance(template, dict):
        return any(_contains(item, placeholder) for item in template.values())
    if isinstance(template, list):
        return any(_contains(item, placeholder) for item in template)
    return False


def _did_you_mean(name: str, choices: Collection[str]) -> str:
    close = difflib.get_close_matches(name, list(choices), n=3, cutoff=0.6)
    return f"; did you mean {', '.join(close)}?" if close else ""

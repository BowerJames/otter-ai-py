"""The catalog: models.dev data plus provider settings, turned into model-stream streams.

    catalog = load_catalog(data_dir, local_catalog)
    model = catalog.model("zai-coding-plan", "glm-5.4", thinking="low")
    async with aclosing(model.stream(system_message="...", messages=[...], tools=[...])) as events:
        async for event in events:                                  # model-stream's neutral events
            ...

As components, two factories:

    component: model-catalog:catalog           # a Catalog: the built-ins, models.dev's snapshot
    config: {providers: ..., models: ...}      # in local/data/model-catalog/, and these changes

    component: model-catalog:model             # a model (called to stream a turn), from a catalog
    config:                                    # component (omit `catalog` for the built-ins alone)
      catalog: !component model-catalog:catalog:example
      provider: zai-coding-plan
      model: glm-5.4
      thinking: low

Acting on a catalog shows how it would build a model without building one:
`method: resolve, args: {provider: ..., model: ..., thinking: ...}` gives the Resolution.

A provider may speak several protocols, each with its own settings section. Without an explicit
protocol, the catalog uses the one models.dev gives the model (from its `npm` package), or the
provider's only configured protocol.

The models.dev snapshot lives in `data_dir` and changes only when `update` is run; building a
stream never touches the network. Async and CLI-free, like every service.
"""

import copy
import difflib
import json
import os
from collections.abc import AsyncGenerator, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

import httpx2
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from otter_core.components import BuildContext, Built, factory
from otter_core.config import load_config
from otter_core.errors import OtterError
from otter_model_catalog.config import (
    THINKING_LEVELS,
    JsonObject,
    BudgetTokens,
    CatalogFile,
    ModelEntry,
    ProtocolSettings,
    ProviderConfig,
    ProviderOverride,
    StreamOverrides,
    ThinkingLevel,
    ThinkingSettings,
)
from otter_model_catalog.events import Resolution, ThinkingChoice, UpdateSummary
from otter_model_stream import service as model_stream
from otter_model_stream.config import PROTOCOLS, ModelConfig, Protocol, StreamConfig, Tool
from otter_model_stream.events import StreamEvent

__all__ = [
    "BUILTIN_PROVIDERS_DIR",
    "SOURCE_URL",
    "STALE_AFTER",
    "Catalog",
    "CatalogError",
    "ModelInfo",
    "ProviderInfo",
    "SnapshotMeta",
    "CatalogModel",
    "builtin_providers",
    "catalog",
    "load_catalog",
    "model",
    "resolve_thinking",
    "update",
]

SOURCE_URL = "https://models.dev/api.json"
SNAPSHOT_FILE = "models-dev.json"
META_FILE = "models-dev.meta.json"
STALE_AFTER = timedelta(days=7)
BUILTIN_PROVIDERS_DIR = Path(__file__).parent / "providers"
NPM_PROTOCOLS: dict[str, Protocol] = {
    "@ai-sdk/openai-compatible": "chat-completions",
    "@ai-sdk/openai": "chat-completions",
    "@openrouter/ai-sdk-provider": "chat-completions",
    "@ai-sdk/anthropic": "anthropic-messages",
}
"""models.dev `npm` packages, by the protocol their providers speak."""
ANTHROPIC_API = "https://api.anthropic.com"
"""Anthropic's own API, which models.dev leaves out (the SDKs' default)."""


class CatalogError(OtterError):
    """The catalog can't build what was asked: unknown or unconfigured provider, model or
    protocol, no snapshot yet, or settings that don't validate."""


# --- models.dev data -----------------------------------------------------------------------
# Lenient on purpose: models.dev adds fields often, and only these are read.


class _Lenient(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class ReasoningOption(_Lenient):
    type: str
    values: list[str] = Field(default_factory=list)
    min: int | None = None
    max: int | None = None


class ModelLimit(_Lenient):
    context: int | None = None
    output: int | None = None


class ModelProvider(_Lenient):
    """A model's own protocol or URL, when it differs from its provider's."""

    npm: str | None = None
    api: str | None = None


class ModelInfo(_Lenient):
    id: str
    name: str = ""
    family: str | None = None
    reasoning: bool = False
    reasoning_options: list[ReasoningOption] | None = None
    tool_call: bool = False
    limit: ModelLimit = Field(default_factory=ModelLimit)
    status: str | None = None
    release_date: str | None = None
    last_updated: str | None = None
    provider: ModelProvider | None = None

    @property
    def deprecated(self) -> bool:
        return self.status == "deprecated"


class ProviderInfo(_Lenient):
    id: str
    name: str = ""
    npm: str = ""
    api: str | None = None
    env: list[str] = Field(default_factory=list)
    doc: str | None = None
    models: dict[str, ModelInfo] = Field(default_factory=dict)


class SnapshotMeta(_Lenient):
    source: str
    fetched_at: datetime
    checked_at: datetime
    etag: str | None = None


# --- Updating the snapshot ------------------------------------------------------------------


async def update(
    data_dir: Path, *, http: httpx2.AsyncClient | None = None, now: datetime | None = None
) -> UpdateSummary:
    """Download models.dev into `data_dir`, or just record the check if it hasn't changed."""
    now = now or datetime.now(UTC)
    snapshot, meta_path = data_dir / SNAPSHOT_FILE, data_dir / META_FILE
    previous = _read_meta(meta_path) if snapshot.is_file() else None
    headers = {"If-None-Match": previous.etag} if previous is not None and previous.etag else {}
    try:
        if http is None:
            async with httpx2.AsyncClient(timeout=120, follow_redirects=True) as own:
                response = await own.get(SOURCE_URL, headers=headers)
        else:
            response = await http.get(SOURCE_URL, headers=headers)
    except httpx2.HTTPError as exc:
        raise CatalogError(f"cannot fetch {SOURCE_URL}: {exc}") from exc

    data_dir.mkdir(parents=True, exist_ok=True)
    if response.status_code == 304 and previous is not None:
        meta = previous.model_copy(update={"checked_at": now})
        _write_atomic(meta_path, meta.model_dump_json(indent=2).encode())
        current = _read_snapshot(snapshot)
        return _summary(current, meta, modified=False)
    if response.status_code != 200:
        raise CatalogError(f"{SOURCE_URL}: HTTP {response.status_code}")
    try:
        fresh = json.loads(response.content)
    except ValueError as exc:
        raise CatalogError(f"{SOURCE_URL}: response is not JSON: {exc}") from exc
    if not isinstance(fresh, dict) or not all(isinstance(p, dict) and "models" in p for p in fresh.values()):
        raise CatalogError(f"{SOURCE_URL}: response is not a models.dev provider catalog")

    old = _read_snapshot(snapshot) if previous is not None else None
    _write_atomic(snapshot, response.content)
    meta = SnapshotMeta(source=SOURCE_URL, fetched_at=now, checked_at=now, etag=response.headers.get("etag"))
    _write_atomic(meta_path, meta.model_dump_json(indent=2).encode())
    return _summary(fresh, meta, modified=True, old=old)


def _summary(
    current: Mapping[str, object], meta: SnapshotMeta, *, modified: bool, old: Mapping[str, object] | None = None
) -> UpdateSummary:
    now_models = _model_statuses(current)
    added = removed = deprecated = []
    if old is not None:
        before = _model_statuses(old)
        added = sorted(now_models.keys() - before.keys())
        removed = sorted(before.keys() - now_models.keys())
        deprecated = sorted(
            key for key, status in now_models.items() if status == "deprecated" and before.get(key, status) != status
        )
    return UpdateSummary(
        source=meta.source,
        modified=modified,
        fetched_at=meta.fetched_at,
        providers=len(current),
        models=len(now_models),
        added=added,
        removed=removed,
        deprecated=deprecated,
    )


def _model_statuses(data: Mapping[str, object]) -> dict[str, str | None]:
    statuses: dict[str, str | None] = {}
    for provider_id, provider in data.items():
        models = provider.get("models", {}) if isinstance(provider, dict) else {}
        for model_id, model in models.items() if isinstance(models, dict) else ():
            status = model.get("status") if isinstance(model, dict) else None
            statuses[f"{provider_id}/{model_id}"] = status if isinstance(status, str) else None
    return statuses


def _read_meta(path: Path) -> SnapshotMeta | None:
    try:
        return SnapshotMeta.model_validate_json(path.read_bytes())
    except (OSError, ValidationError):
        return None


def _read_snapshot(path: Path) -> dict[str, object]:
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise CatalogError(f"{path}: not a models.dev snapshot; run `otter model-catalog update`")
    return data


def _write_atomic(path: Path, content: bytes) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


# --- Providers -----------------------------------------------------------------------------


def builtin_providers(directory: Path = BUILTIN_PROVIDERS_DIR) -> dict[str, ProviderConfig]:
    """The provider settings that ship with the package, by provider id (the file's name)."""
    return {path.stem: load_config(path, ProviderConfig) for path in sorted(directory.glob("*.yaml"))}


def _merge_providers(
    builtin: Mapping[str, ProviderConfig], local: Mapping[str, ProviderOverride]
) -> dict[str, ProviderConfig]:
    merged = dict(builtin)
    for provider_id, override in local.items():
        base = builtin[provider_id].model_dump(mode="json", exclude_none=True) if provider_id in builtin else {}
        changes = override.model_dump(mode="json", exclude_unset=True, exclude_none=True)
        try:
            merged[provider_id] = ProviderConfig.model_validate(_deep_merge(base, changes))
        except ValidationError as exc:
            hint = "" if provider_id in builtin else " (not a built-in provider, so give its full settings)"
            raise CatalogError(f"local settings for provider {provider_id!r} are invalid{hint}: {exc}") from exc
    return merged


def _merge_models(
    data: Mapping[str, object], local: CatalogFile
) -> tuple[dict[str, object], dict[tuple[str, str], str]]:
    """models.dev data with the local file's models applied, and where each changed model came from."""
    merged = dict(data)
    sources: dict[tuple[str, str], str] = {}
    for provider_id, entries in local.models.items():
        raw = merged.get(provider_id)
        provider: dict[str, JsonValue] = (
            copy.deepcopy(raw) if isinstance(raw, dict) else {"id": provider_id, "name": provider_id}
        )
        models = provider.get("models")
        if not isinstance(models, dict):
            models = provider["models"] = {}
        for model_id, entry in entries.items():
            current = models.get(model_id)
            known = isinstance(current, dict)
            base: dict[str, JsonValue] = current if isinstance(current, dict) else {"id": model_id, "name": model_id}
            models[model_id] = _deep_merge(base, entry.model_dump(mode="json", exclude_unset=True))
            sources[(provider_id, model_id)] = "models.dev + local catalog" if known else "local catalog"
        merged[provider_id] = provider
    return merged, sources


# --- The catalog ---------------------------------------------------------------------------


def load_catalog(data_dir: Path, local: CatalogFile | None = None) -> "Catalog":
    """The catalog from the snapshot in `data_dir`, built-in providers and an optional local file."""
    snapshot = data_dir / SNAPSHOT_FILE
    meta = _read_meta(data_dir / META_FILE)
    if not snapshot.is_file() or meta is None:
        raise CatalogError(f"no models.dev snapshot in {data_dir}; run `otter model-catalog update` first")
    local = local or CatalogFile()
    data, sources = _merge_models(_read_snapshot(snapshot), local)
    return Catalog(
        data=data,
        meta=meta,
        providers=_merge_providers(builtin_providers(), local.providers),
        local=local,
        sources=sources,
    )


class Catalog:
    def __init__(
        self,
        *,
        data: Mapping[str, object],
        meta: SnapshotMeta,
        providers: Mapping[str, ProviderConfig],
        local: CatalogFile,
        sources: Mapping[tuple[str, str], str] | None = None,
    ) -> None:
        self._data = data
        self._parsed: dict[str, ProviderInfo] = {}
        self._sources = dict(sources or {})
        self.meta = meta
        self.providers = dict(providers)
        """Effective provider settings: built-in, with local changes applied."""
        self.local = local

    def age(self, now: datetime | None = None) -> timedelta:
        """Time since models.dev was last checked."""
        return (now or datetime.now(UTC)) - self.meta.checked_at

    def provider_ids(self) -> list[str]:
        return sorted(self._data)

    def provider_info(self, provider_id: str) -> ProviderInfo:
        if provider_id not in self._parsed:
            raw = self._data.get(provider_id)
            if raw is None:
                raise CatalogError(
                    f"no provider {provider_id!r} in models.dev or the local catalog"
                    f"{_did_you_mean(provider_id, self._data)}"
                )
            self._parsed[provider_id] = ProviderInfo.model_validate(raw)
        return self._parsed[provider_id]

    def model_info(self, provider_id: str, model_id: str) -> ModelInfo:
        provider = self.provider_info(provider_id)
        model = provider.models.get(model_id)
        if model is None:
            raise CatalogError(
                f"no model {model_id!r} for {provider_id} in models.dev or the local catalog"
                f"{_did_you_mean(model_id, provider.models)}"
            )
        return model

    def model_source(self, provider_id: str, model_id: str) -> str:
        """Where a model's data came from: models.dev, the local catalog, or both."""
        return self._sources.get((provider_id, model_id), "models.dev")

    def models(
        self,
        *,
        providers: Collection[str] | None = None,
        search: str | None = None,
        tools: bool = False,
        reasoning: bool = False,
        include_deprecated: bool = False,
    ) -> list[tuple[str, ModelInfo]]:
        """Models matching every filter, by provider then model id. `providers=None` means all."""
        found: list[tuple[str, ModelInfo]] = []
        needle = search.lower() if search else None
        for provider_id in sorted(providers if providers is not None else self._data):
            if provider_id not in self._data:
                continue
            for model in self.provider_info(provider_id).models.values():
                if (
                    (needle is None or needle in f"{provider_id}/{model.id} {model.name}".lower())
                    and (not tools or model.tool_call)
                    and (not reasoning or model.reasoning)
                    and (include_deprecated or not model.deprecated)
                ):
                    found.append((provider_id, model))
        return sorted(found, key=lambda item: (item[0], item[1].id))

    def provider_config(self, provider_id: str) -> ProviderConfig:
        config = self.providers.get(provider_id)
        if config is None:
            configured = ", ".join(sorted(self.providers)) or "none"
            raise CatalogError(
                f"provider {provider_id!r} is not configured (configured: {configured}); add it to the package's "
                "providers/ or to a local catalog file"
            )
        return config

    def native_protocol(self, provider_id: str, model_id: str) -> Protocol | None:
        """The protocol models.dev gives the model: its own npm package, else its provider's."""
        info = self.provider_info(provider_id)
        model = self.model_info(provider_id, model_id)
        npm = (model.provider.npm if model.provider else None) or info.npm
        return NPM_PROTOCOLS.get(npm)

    def choose_protocol(
        self, provider_id: str, model_id: str, requested: Protocol | None = None
    ) -> tuple[Protocol, str]:
        """The protocol to use for a model, and why: asked for, models.dev's, or the only one configured."""
        configured = self.provider_config(provider_id).protocols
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

    def protocol_settings(self, provider_id: str, protocol: Protocol) -> ProtocolSettings:
        return self.provider_config(provider_id).protocols[protocol]

    def thinking_options(self, provider_id: str, model_id: str, protocol: Protocol) -> tuple[bool, list[ReasoningOption]]:
        """Whether the model reasons over `protocol`, and its thinking options: models.dev's, with
        the protocol settings' own `thinking_options` replacing any of the same type."""
        model = self.model_info(provider_id, model_id)
        added = self.protocol_settings(provider_id, protocol).thinking_options or []
        options = {option.type: option for option in model.reasoning_options or []}
        options.update({option.type: ReasoningOption.model_validate(option.model_dump()) for option in added})
        return model.reasoning or bool(added), list(options.values())

    def base_url(self, provider_id: str, model_id: str, protocol: Protocol) -> str:
        """The API URL for a model over `protocol`: the protocol settings' own, else models.dev's."""
        settings = self.protocol_settings(provider_id, protocol)
        if settings.base_url is not None:
            return str(settings.base_url)
        info = self.provider_info(provider_id)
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
                    f"set protocols.{protocol}.base_url in a local catalog file"
                )
            # models.dev gives the AI SDK's base URL; the Anthropic SDK adds /v1 itself.
            return api.removesuffix("/").removesuffix("/v1") if protocol == "anthropic-messages" else api
        raise CatalogError(f"models.dev gives no {protocol} URL for {provider_id}; set protocols.{protocol}.base_url")

    def resolve(
        self,
        provider: str,
        model: str,
        *,
        protocol: Protocol | None = None,
        thinking: ThinkingLevel | None = None,
        overrides: StreamOverrides | None = None,
    ) -> Resolution:
        """How `model` would build `provider`'s `model`: the protocol and why, how thinking was
        mapped, and the settings, with the API key as its reference. Nothing is streamed."""
        return self.model(provider, model, protocol=protocol, thinking=thinking, overrides=overrides).resolution

    def model(
        self,
        provider: str,
        model: str,
        *,
        protocol: Protocol | None = None,
        thinking: ThinkingLevel | None = None,
        overrides: StreamOverrides | None = None,
        client: model_stream.Client | None = None,
    ) -> "CatalogModel":
        """Build `provider`'s `model`. Settings are layered: the URL, the protocol's settings, the
        thinking level, then `overrides`. The result is checked as the protocol's own config now,
        so mistakes (or an unset API key) fail here. `client` is a pre-built SDK client (tests)."""
        model_info = self.model_info(provider, model)
        config = self.provider_config(provider)
        chosen, reason = self.choose_protocol(provider, model, protocol)
        settings = config.protocols[chosen]
        overrides = overrides or StreamOverrides()
        if overrides.caching is not None and chosen != "anthropic-messages":
            raise CatalogError(f"caching applies to anthropic-messages only, not {chosen}")

        client_settings: dict[str, JsonValue] = {
            "base_url": self.base_url(provider, model, chosen),
            "api_key": settings.api_key or config.api_key,
            **(settings.client.model_dump(exclude_none=True) if settings.client else {}),
        }
        request: dict[str, JsonValue] = {"model": model, **copy.deepcopy(settings.request or {})}
        max_tokens = overrides.request.get("max_tokens", request.get("max_tokens"))
        reasons, options = self.thinking_options(provider, model, chosen)
        patch, choice = resolve_thinking(
            thinking,
            model_id=model,
            reasoning=reasons,
            options=options,
            settings=settings.thinking or ThinkingSettings(),
            budgets=self.local.budget_tokens,
            max_tokens=max_tokens if isinstance(max_tokens, int) else None,
        )
        request = _deep_merge(request, patch)
        client_settings = _deep_merge(client_settings, overrides.client)
        request = _deep_merge(request, overrides.request)

        resolution = Resolution(
            provider=provider,
            model=model,
            protocol=chosen,
            protocol_reason=reason,
            thinking=choice,
            client=client_settings,
            request=request,
            caching=overrides.caching or settings.caching,
        )
        where = f"{provider}/{model} over {chosen}"
        try:
            model_config = ModelConfig(
                protocol=chosen, client=client_settings, request=request, caching=resolution.caching
            )
            built = model_stream.build_model(model_config, client=client)
        except (ValidationError, model_stream.ModelStreamError) as exc:
            raise CatalogError(f"{where}: the built model settings are invalid: {exc}") from exc
        return CatalogModel(resolution=resolution, supports_tools=model_info.tool_call, built=built)


@dataclass(frozen=True)
class CatalogModel:
    """A model built from the catalog: it streams any conversation as model-stream's neutral
    events, with the settings `resolution` describes. Wrap `stream(...)` in contextlib.aclosing."""

    resolution: Resolution
    supports_tools: bool
    built: model_stream.ConfigModel

    @property
    def settings(self) -> ModelConfig:
        """The model-stream model component this model is: settings without a conversation."""
        return self.built.config

    def stream_config(
        self,
        *,
        system_message: str | None,
        messages: Sequence[model_stream.ConversationMessage],
        tools: Sequence[Tool] = (),
    ) -> StreamConfig:
        """The model-stream StreamConfig for one turn, checked against its protocol."""
        where = f"{self.resolution.provider}/{self.resolution.model}"
        if tools and not self.supports_tools:
            raise CatalogError(f"{where} does not support tool calls (models.dev tool_call: false)")
        try:
            config = self.built.stream_config(system_message=system_message, messages=messages, tools=tools)
            model_stream.prepare(config)
        except model_stream.ModelStreamError as exc:
            raise CatalogError(f"{where} over {self.resolution.protocol}: {exc}") from exc
        return config

    def stream(
        self,
        *,
        system_message: str | None,
        messages: Sequence[model_stream.ConversationMessage],
        tools: Sequence[Tool] = (),
    ) -> AsyncGenerator[StreamEvent]:
        """Stream one turn as model-stream's neutral events."""
        config = self.stream_config(system_message=system_message, messages=messages, tools=tools)
        return model_stream.stream(config, client=self.built.client)



# --- Factories -----------------------------------------------------------------------------

PACKAGE = "model-catalog"

Model = Callable[..., AsyncGenerator[StreamEvent]]
"""A model: streams one turn when called as `model(system_message=..., messages=..., tools=...)`."""


@factory
def catalog(
    providers: Annotated[
        dict[str, ProviderOverride], Field(description="By provider id: changes to merge, or a new provider.")
    ] = {},  # noqa: B006  # validated into a fresh dict for each component
    models: Annotated[
        dict[str, dict[str, ModelEntry]], Field(description="By provider id, then model id: models to add or correct.")
    ] = {},  # noqa: B006
    budget_tokens: Annotated[BudgetTokens, Field(description="Token budgets for the shared scale.")] = BudgetTokens(),
    *,
    context: BuildContext,
) -> Catalog:
    """The catalog: models.dev's snapshot (in local/data/model-catalog/, from `otter model-catalog
    update`) and the built-in providers, with these changes applied over them."""
    return load_catalog(
        context.data_dir(PACKAGE), CatalogFile(providers=providers, models=models, budget_tokens=budget_tokens)
    )


@factory
def model(
    provider: Annotated[str, Field(min_length=1, description="Provider id, e.g. zai-coding-plan.")],
    model: Annotated[str, Field(min_length=1, description="Model id, e.g. glm-5.4.")],
    catalog: Annotated[
        Built[Catalog] | None,
        Field(description="A model-catalog:catalog component; omit for the built-ins and models.dev alone."),
    ] = None,
    protocol: Annotated[
        Protocol | None, Field(description="The protocol to use; omit for the one models.dev gives the model.")
    ] = None,
    thinking: Annotated[
        ThinkingLevel | None,
        Field(description="Thinking level, mapped to the nearest the model supports. Omit to send nothing."),
    ] = None,
    overrides: Annotated[StreamOverrides, Field(description="Settings applied last.")] = StreamOverrides(),
    *,
    context: BuildContext,
) -> Model:
    """A model from the catalog: streams one turn of any conversation when called. Settings are
    layered: the provider's, the protocol's, the thinking level's, then `overrides`; they are
    checked now, so a mistake (or an unset API key) fails when the component is built."""
    found = catalog if catalog is not None else load_catalog(context.data_dir(PACKAGE))
    return found.model(provider, model, protocol=protocol, thinking=thinking, overrides=overrides).stream

# --- Thinking ------------------------------------------------------------------------------


def resolve_thinking(
    level: ThinkingLevel | None,
    *,
    model_id: str,
    reasoning: bool,
    options: Sequence[ReasoningOption],
    settings: ThinkingSettings,
    budgets: BudgetTokens,
    max_tokens: int | None = None,
) -> tuple[dict[str, JsonValue], ThinkingChoice | None]:
    """Map a level on the shared scale to request settings: the nearest effort value (ties round
    up), a toggle, or a token budget, as the model's options and the protocol's settings allow.
    Returns the patch to merge into the request and a description of the choice."""
    if level is None:
        return {}, None
    notes: list[str] = []

    def nothing(note: str) -> tuple[dict[str, JsonValue], ThinkingChoice]:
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

    patch: dict[str, JsonValue] = {}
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


def _deep_merge(base: Mapping[str, JsonValue], changes: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """`base` with `changes` applied: mappings merge key by key, anything else replaces."""
    merged = copy.deepcopy(dict(base))
    _merge_into(merged, changes)
    return merged


def _merge_into(target: dict[str, JsonValue], changes: Mapping[str, JsonValue]) -> None:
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

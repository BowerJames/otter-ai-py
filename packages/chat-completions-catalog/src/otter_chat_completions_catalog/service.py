"""The catalog: models.dev data plus provider settings, turned into chat-completions streams.

    catalog = load_catalog(data_dir, local_providers)          # paths come from cli.py
    streamer = catalog.streamer("zai-coding-plan", "glm-5.4", thinking="medium")
    async with aclosing(streamer(messages=[...], tools=[...], system_message="...")) as events:
        async for event in events:                                 # chat-completions events
            ...

The models.dev snapshot lives in `data_dir` and changes only when `update` is run; building a
stream never touches the network. Async and CLI-free, like every service.
"""

import copy
import difflib
import json
import os
from collections.abc import AsyncGenerator, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx2
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from otter_chat_completions.config import AssistantMessage, StreamConfig, Tool, ToolMessage, UserMessage
from otter_chat_completions.events import StreamEvent
from otter_chat_completions.service import stream as stream_completion
from otter_chat_completions_catalog.config import (
    THINKING_LEVELS,
    BudgetTokens,
    ProviderConfig,
    ProviderOverride,
    ProvidersConfig,
    StreamOverrides,
    ThinkingLevel,
    ThinkingSettings,
)
from otter_chat_completions_catalog.events import Resolution, ThinkingChoice, UpdateSummary
from otter_core.config import load_config
from otter_core.errors import OtterError

__all__ = [
    "BUILTIN_PROVIDERS_DIR",
    "SOURCE_URL",
    "STALE_AFTER",
    "Catalog",
    "CatalogError",
    "ModelInfo",
    "ProviderInfo",
    "SnapshotMeta",
    "Streamer",
    "builtin_providers",
    "load_catalog",
    "resolve_thinking",
    "update",
]

SOURCE_URL = "https://models.dev/api.json"
SNAPSHOT_FILE = "models-dev.json"
META_FILE = "models-dev.meta.json"
STALE_AFTER = timedelta(days=7)
BUILTIN_PROVIDERS_DIR = Path(__file__).parent / "providers"
OPENAI_COMPATIBLE = frozenset({"@ai-sdk/openai-compatible", "@ai-sdk/openai", "@openrouter/ai-sdk-provider"})
"""models.dev `npm` values whose providers speak the OpenAI chat completions API."""


class CatalogError(OtterError):
    """The catalog can't build what was asked: unknown or unconfigured provider, unknown model,
    no snapshot yet, or settings that don't validate."""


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
        raise CatalogError(f"{path}: not a models.dev snapshot; run `otter chat-completions-catalog update`")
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


# --- The catalog ---------------------------------------------------------------------------


def load_catalog(data_dir: Path, local: ProvidersConfig | None = None) -> "Catalog":
    """The catalog from the snapshot in `data_dir`, built-in providers and optional local changes."""
    snapshot = data_dir / SNAPSHOT_FILE
    meta = _read_meta(data_dir / META_FILE)
    if not snapshot.is_file() or meta is None:
        raise CatalogError(f"no models.dev snapshot in {data_dir}; run `otter chat-completions-catalog update` first")
    local = local or ProvidersConfig()
    return Catalog(
        data=_read_snapshot(snapshot),
        meta=meta,
        providers=_merge_providers(builtin_providers(), local.providers),
        local=local,
    )


class Catalog:
    def __init__(
        self,
        *,
        data: Mapping[str, object],
        meta: SnapshotMeta,
        providers: Mapping[str, ProviderConfig],
        local: ProvidersConfig,
    ) -> None:
        self._data = data
        self._parsed: dict[str, ProviderInfo] = {}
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
                raise CatalogError(f"models.dev has no provider {provider_id!r}{_did_you_mean(provider_id, self._data)}")
            self._parsed[provider_id] = ProviderInfo.model_validate(raw)
        return self._parsed[provider_id]

    def model_info(self, provider_id: str, model_id: str) -> ModelInfo:
        provider = self.provider_info(provider_id)
        model = provider.models.get(model_id)
        if model is None:
            raise CatalogError(
                f"models.dev has no model {model_id!r} for {provider_id}{_did_you_mean(model_id, provider.models)}"
            )
        return model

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
                "providers/ or to a local providers file"
            )
        return config

    def streamer(
        self,
        provider: str,
        model: str,
        thinking: ThinkingLevel | None = None,
        overrides: StreamOverrides | None = None,
    ) -> "Streamer":
        """Build the stream function for `provider`'s `model`. Settings are layered: models.dev's
        URL, the provider's settings, the thinking level, then `overrides`. The result is checked
        as a chat-completions StreamConfig now, so mistakes (or an unset API key) fail here."""
        info = self.provider_info(provider)
        model_info = self.model_info(provider, model)
        config = self.provider_config(provider)

        protocol = (model_info.provider.npm if model_info.provider else None) or info.npm
        if protocol not in OPENAI_COMPATIBLE:
            raise CatalogError(f"{provider}/{model} uses {protocol}, not an OpenAI-compatible API")
        base_url = (
            str(config.base_url)
            if config.base_url is not None
            else (model_info.provider.api if model_info.provider else None) or info.api
        )
        if base_url is None:
            raise CatalogError(f"models.dev gives no API URL for {provider}; set base_url in its provider settings")

        client: dict[str, JsonValue] = {
            "base_url": base_url,
            "api_key": config.api_key,
            **config.client.model_dump(exclude_none=True),
        }
        request: dict[str, JsonValue] = {"model": model, **copy.deepcopy(config.request)}
        patch, choice = resolve_thinking(thinking, model_info, config.thinking, self.local.budget_tokens)
        request = _deep_merge(request, patch)
        if overrides is not None:
            client = _deep_merge(client, overrides.client)
            request = _deep_merge(request, overrides.request)

        streamer = Streamer(
            resolution=Resolution(
                provider=provider, model=model, thinking=choice, client=client, request=request
            ),
            system_role=config.system_role,
            supports_tools=model_info.tool_call,
        )
        streamer.config(messages=[UserMessage(role="user", content="(settings check)")])
        return streamer


@dataclass(frozen=True)
class Streamer:
    """A stream function with its settings built in. Call it with the conversation."""

    resolution: Resolution
    system_role: str
    supports_tools: bool

    def config(
        self,
        *,
        messages: Sequence[UserMessage | AssistantMessage | ToolMessage],
        tools: Sequence[Tool] = (),
        system_message: str | None = None,
    ) -> StreamConfig:
        """The chat-completions StreamConfig for one call."""
        where = f"{self.resolution.provider}/{self.resolution.model}"
        if tools and not self.supports_tools:
            raise CatalogError(f"{where} does not support tool calls (models.dev tool_call: false)")
        for message in messages:
            if not isinstance(message, (UserMessage, AssistantMessage, ToolMessage)):
                raise CatalogError(
                    f"messages may hold user, assistant and tool messages only, not {type(message).__name__}; "
                    "pass instructions as system_message"
                )
        conversation: list[JsonValue] = []
        if system_message is not None:
            conversation.append({"role": self.system_role, "content": system_message})
        conversation.extend(message.model_dump(mode="json", exclude_none=True) for message in messages)
        request: dict[str, JsonValue] = {**self.resolution.request, "messages": conversation}
        if tools:
            request["tools"] = [tool.model_dump(mode="json", exclude_none=True) for tool in tools]
        try:
            return StreamConfig.model_validate({"client": self.resolution.client, "request": request})
        except ValidationError as exc:
            raise CatalogError(f"{where}: the built stream config is invalid: {exc}") from exc

    def __call__(
        self,
        *,
        messages: Sequence[UserMessage | AssistantMessage | ToolMessage],
        tools: Sequence[Tool] = (),
        system_message: str | None = None,
        client: AsyncOpenAI | None = None,
    ) -> AsyncGenerator[StreamEvent]:
        """Stream one turn: chat-completions events. Wrap the result in contextlib.aclosing."""
        config = self.config(messages=messages, tools=tools, system_message=system_message)
        return stream_completion(config, client=client)


# --- Thinking ------------------------------------------------------------------------------


def resolve_thinking(
    level: ThinkingLevel | None,
    model: ModelInfo,
    settings: ThinkingSettings,
    budgets: BudgetTokens,
) -> tuple[dict[str, JsonValue], ThinkingChoice | None]:
    """Map a level on the shared scale to request settings for `model`: the nearest effort value
    (ties round up), a toggle, or a token budget, as the model and provider allow. Returns the
    settings to merge into the request and a description of the choice."""
    if level is None:
        return {}, None
    notes: list[str] = []

    def nothing(note: str) -> tuple[dict[str, JsonValue], ThinkingChoice]:
        return {}, ThinkingChoice(requested=level, applied=None, notes=[*notes, note])

    if not model.reasoning:
        return nothing(f"{model.id} does not reason; nothing sent")
    options = {option.type: option for option in model.reasoning_options or []}
    if not options:
        return nothing(f"models.dev lists no thinking options for {model.id}; nothing sent")

    effort = options.get("effort") if settings.effort is not None else None
    toggle = options.get("toggle") if settings.toggle is not None else None
    budget = options.get("budget_tokens") if settings.budget_tokens is not None else None
    for kind in options.keys() - {"effort", "toggle", "budget_tokens"}:
        notes.append(f"unknown thinking option {kind!r} ignored")
    for kind, usable in (("effort", effort), ("toggle", toggle), ("budget_tokens", budget)):
        if kind in options and usable is None:
            notes.append(f"the provider settings have no way to send {kind} thinking")
    effort_values = [value for value in THINKING_LEVELS if effort is not None and value in effort.values]

    patch: dict[str, JsonValue] = {}
    applied: list[str] = []

    def send_toggle(on: bool) -> None:
        assert settings.toggle is not None
        _merge_into(patch, {"extra_body": settings.toggle.enable if on else settings.toggle.disable})
        applied.append("toggle on" if on else "toggle off")

    def send_effort(value: ThinkingLevel) -> None:
        if settings.effort == "reasoning_effort":
            _merge_into(patch, {"reasoning_effort": value})
            applied.append(f"reasoning_effort: {value}")
        else:
            assert isinstance(settings.effort, dict)
            _merge_into(patch, {"extra_body": _fill(settings.effort, "${effort}", value)})
            applied.append(f"effort: {value}")

    def send_budget(tokens: int) -> None:
        assert settings.budget_tokens is not None
        _merge_into(patch, {"extra_body": _fill(settings.budget_tokens, "${budget}", tokens)})
        applied.append(f"budget_tokens: {tokens}")

    if level == "none":
        if "none" in effort_values:
            send_effort("none")
        elif toggle is not None:
            send_toggle(False)
        elif effort_values:
            send_effort(effort_values[0])
            notes.append(f"{model.id} can't turn thinking off; used the lowest effort")
        elif budget is not None:
            send_budget(budget.min or budgets.minimal)
            notes.append(f"{model.id} can't turn thinking off; used the smallest budget")
    else:
        if toggle is not None:
            send_toggle(True)
        candidates = [value for value in effort_values if value != "none"]
        if candidates:
            send_effort(_nearest(level, candidates))
        elif budget is not None:
            tokens = getattr(budgets, level)
            clamped = max(budget.min or tokens, min(budget.max or tokens, tokens))
            if clamped != tokens:
                notes.append(f"budget {tokens} clamped to {model.id}'s range")
            send_budget(clamped)

    if not applied:
        return nothing(f"nothing the provider can send expresses {level!r} for {model.id}")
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


def _did_you_mean(name: str, choices: Collection[str]) -> str:
    close = difflib.get_close_matches(name, list(choices), n=3, cutoff=0.6)
    return f"; did you mean {', '.join(close)}?" if close else ""

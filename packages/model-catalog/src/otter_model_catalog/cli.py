"""Thin CLI for the catalog's utilities. The gateway mounts `app` as `otter model-catalog`.

- `update` refreshes the models.dev snapshot in local/data/model-catalog/.
- `list` and `show` read it; they never touch the network.

`--catalog <component>` applies a `model-catalog:catalog` component (a reference below
local/components/, or a path) over the built-in providers and models.dev. Models are built and
streamed as components: `otter <a model-catalog:model component> run --action ...`.
"""

import json
import sys
from datetime import timedelta
from pathlib import Path

import cyclopts

from otter_core.components import build_component
from otter_core.paths import data_dir, root_dir
from otter_model_catalog import service
from otter_model_catalog.config import THINKING_LEVELS, ThinkingSettings
from otter_model_catalog.events import ThinkingChoice
from otter_model_catalog.service import Catalog, ModelInfo
from otter_model_stream.config import PROTOCOLS

PACKAGE = "model-catalog"
LIST_LIMIT = 50

app = cyclopts.App(
    name=PACKAGE,
    help="Build models from the models.dev catalog by provider, model, protocol and thinking level.",
    default_parameter=cyclopts.Parameter(negative=()),
)

@app.command
async def update() -> None:
    """Refresh the models.dev snapshot that every other command reads."""
    summary = await service.update(_data_dir())
    when = summary.fetched_at.strftime("%Y-%m-%d %H:%M UTC")
    if not summary.modified:
        print(f"models.dev unchanged since {when}: {summary.providers} providers, {summary.models} models")
        return
    print(f"models.dev fetched {when}: {summary.providers} providers, {summary.models} models")
    for sign, names in (("+", summary.added), ("-", summary.removed), ("!", summary.deprecated)):
        for name in names[:LIST_LIMIT]:
            print(f"{sign} {name}{'  (deprecated)' if sign == '!' else ''}")
        if len(names) > LIST_LIMIT:
            print(f"{sign} ... and {len(names) - LIST_LIMIT} more")


@app.command(name="list")
async def list_models(
    *,
    provider: list[str] | None = None,
    search: str | None = None,
    tools: bool = False,
    reasoning: bool = False,
    include_deprecated: bool = False,
    all_providers: bool = False,
    catalog: str | None = None,
) -> None:
    """List models of the configured providers: id, protocol, thinking options, limits.

    Parameters
    ----------
    provider
        Only this provider; repeat for several.
    search
        Only models whose id or name contains this text.
    tools
        Only models that can call tools.
    reasoning
        Only models that reason.
    include_deprecated
        Include models models.dev marks deprecated.
    all_providers
        Search every provider, not only configured ones.
    catalog
        A model-catalog:catalog component to apply over the built-ins: a reference or a path.
    """
    loaded = await _catalog(catalog)
    scope = provider if provider else (None if all_providers else sorted(loaded.providers))
    found = loaded.models(
        providers=scope, search=search, tools=tools, reasoning=reasoning, include_deprecated=include_deprecated
    )
    for provider_id, model in found:
        print(_describe(loaded, provider_id, model))
    _note(f"{len(found)} models")


@app.command
async def show(provider: str, model: str, *, catalog: str | None = None) -> None:
    """Show one model, its provider's effective settings, and what each thinking level sends
    over each configured protocol.

    Parameters
    ----------
    provider
        Provider id.
    model
        Model id.
    catalog
        A model-catalog:catalog component to apply over the built-ins: a reference or a path.
    """
    loaded = await _catalog(catalog)
    info = loaded.model_info(provider, model)
    native = loaded.native_protocol(provider, model)
    print(f"{provider}/{model}  {info.name}")
    print(f"  source: {loaded.model_source(provider, model)}   models.dev protocol: {native or 'unsupported'}")
    print(f"  status: {info.status or 'active'}   released: {info.release_date or '?'}")
    print(f"  limits: {_tokens(info.limit.context)} context, {_tokens(info.limit.output)} output")
    print(f"  tools: {'yes' if info.tool_call else 'no'}")
    config = loaded.providers.get(provider)
    if config is None:
        print(f"  provider {provider} is not configured, so models can't be built for it")
        return
    local = loaded.local.providers.get(provider)
    if local is not None:
        print(f"  local catalog changes: {', '.join(_changed_paths(local.model_dump(exclude_unset=True)))}")
    if config.api_key is not None:
        print(f"  api_key: {config.api_key}")
    for protocol in (p for p in PROTOCOLS if p in config.protocols):
        default = "  (default)" if protocol == native else ""
        print(f"  {protocol}{default}:")
        try:
            print(f"    base_url: {loaded.base_url(provider, model, protocol)}")
        except service.CatalogError as exc:
            print(f"    base_url: {exc}")
        settings = config.protocols[protocol].model_dump(mode="json", exclude_none=True, exclude_defaults=True)
        for key, value in settings.items():
            if key != "base_url":
                print(f"    {key}: {json.dumps(value, ensure_ascii=False)}")
        reasons, options = loaded.thinking_options(provider, model, protocol)
        print(f"    thinking options: {_options(reasons, options)}")
        for level in THINKING_LEVELS:
            _, choice = service.resolve_thinking(
                level,
                model_id=model,
                reasoning=reasons,
                options=options,
                settings=config.protocols[protocol].thinking or ThinkingSettings(),
                budgets=loaded.local.budget_tokens,
            )
            print(f"      {level:<8} → {_choice(choice)}")


def _data_dir() -> Path:
    return data_dir(PACKAGE)


async def _catalog(ref: str | None) -> Catalog:
    if ref is None:
        catalog = service.load_catalog(_data_dir())
    else:
        catalog = await build_component(ref, Catalog, root=root_dir(), what="--catalog")
    age = catalog.age()
    if age > service.STALE_AFTER:
        _note(f"[catalog: models.dev was last checked {age // timedelta(days=1)} days ago; run `otter {PACKAGE} update`]")
    return catalog


def _describe(catalog: Catalog, provider_id: str, model: ModelInfo) -> str:
    flags = " ".join(flag for flag, on in (("tools", model.tool_call), ("deprecated", model.deprecated)) if on)
    name = f"{provider_id}/{model.id}"
    protocol = catalog.native_protocol(provider_id, model.id) or "-"
    return (
        f"{name:<44} {protocol:<19} {_options(model.reasoning, model.reasoning_options or []):<34} "
        f"{_tokens(model.limit.context):>6} ctx {_tokens(model.limit.output):>6} out  {flags}"
    ).rstrip()


def _options(reasons: bool, options: list[service.ReasoningOption]) -> str:
    if not reasons:
        return "no"
    parts = []
    for option in options:
        if option.type == "effort":
            parts.append(f"effort {'|'.join(option.values)}")
        elif option.type == "budget_tokens":
            parts.append(f"budget {option.min or '?'}-{option.max or '?'}")
        else:
            parts.append(option.type)
    return ", ".join(parts) or "yes (no options)"


def _changed_paths(changes: dict[str, object], prefix: str = "") -> list[str]:
    """Dotted paths of the leaves a local file sets, e.g. protocols.anthropic-messages.request.max_tokens."""
    paths: list[str] = []
    for key, value in changes.items():
        if isinstance(value, dict) and value:
            paths.extend(_changed_paths(value, f"{prefix}{key}."))
        else:
            paths.append(f"{prefix}{key}")
    return paths


def _choice(choice: ThinkingChoice | None) -> str:
    if choice is None:
        return "nothing sent"
    text = choice.applied or "nothing sent"
    return f"{text} ({'; '.join(choice.notes)})" if choice.notes else text


def _tokens(count: int | None) -> str:
    if count is None:
        return "?"
    return f"{count // 1000}k" if count >= 1000 else str(count)


def _note(line: str) -> None:
    sys.stdout.flush()
    print(line, file=sys.stderr, flush=True)

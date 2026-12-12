"""Thin CLI adapter for the catalog. The gateway mounts `app` as `otter model-catalog`.

- `update` refreshes the models.dev snapshot in local/data/model-catalog/.
- `list` and `show` read it; they and `stream` never touch the network for catalog data.
- `stream <name>` runs local/commands/model-catalog/stream/<name>.yaml: it builds the model its
  `model` names (a component in local/components/model-catalog/model/, or written inline), prints
  the protocol and how thinking was mapped, then streams and records like `otter model-stream
  stream`. The run record keeps the config with each component in place of its name.

`--catalog <name>` (or a model component's `catalog: <name>`) applies the catalog component
local/components/model-catalog/catalog/<name>.yaml over the built-in providers and models.dev.
"""

import json
import sys
from contextlib import aclosing
from datetime import timedelta
from pathlib import Path
from typing import Annotated

import cyclopts

from otter_core.components import Component
from otter_core.config import command_config_path, load_config, resolve_component
from otter_core.paths import data_dir
from otter_core.runs.recorder import open_run, runs_dir
from otter_model_catalog import service
from otter_model_catalog.config import (
    THINKING_LEVELS,
    CatalogFile,
    CatalogModelConfig,
    CatalogStreamConfig,
    ThinkingSettings,
)
from otter_model_catalog.events import Resolution, ThinkingChoice
from otter_model_catalog.service import Catalog, ModelInfo
from otter_model_stream.config import PROTOCOLS
from otter_model_stream.render import renderer_for

PACKAGE = "model-catalog"
LIST_LIMIT = 50

app = cyclopts.App(
    name=PACKAGE,
    help="Build model streams from the models.dev catalog by provider, model, protocol and thinking level.",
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
def list_models(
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
        A local catalog file to apply over the built-ins.
    """
    loaded = _catalog(catalog)
    scope = provider if provider else (None if all_providers else sorted(loaded.providers))
    found = loaded.models(
        providers=scope, search=search, tools=tools, reasoning=reasoning, include_deprecated=include_deprecated
    )
    for provider_id, model in found:
        print(_describe(loaded, provider_id, model))
    _note(f"{len(found)} models")


@app.command
def show(provider: str, model: str, *, catalog: str | None = None) -> None:
    """Show one model, its provider's effective settings, and what each thinking level sends
    over each configured protocol.

    Parameters
    ----------
    provider
        Provider id.
    model
        Model id.
    catalog
        A local catalog file to apply over the built-ins.
    """
    loaded = _catalog(catalog)
    info = loaded.model_info(provider, model)
    native = loaded.native_protocol(provider, model)
    print(f"{provider}/{model}  {info.name}")
    print(f"  source: {loaded.model_source(provider, model)}   models.dev protocol: {native or 'unsupported'}")
    print(f"  status: {info.status or 'active'}   released: {info.release_date or '?'}")
    print(f"  limits: {_tokens(info.limit.context)} context, {_tokens(info.limit.output)} output")
    print(f"  tools: {'yes' if info.tool_call else 'no'}")
    config = loaded.providers.get(provider)
    if config is None:
        print(f"  provider {provider} is not configured, so streams can't be built for it")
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


@app.command
async def stream(config: str, *, as_json: Annotated[bool, cyclopts.Parameter(name="--json")] = False) -> None:
    """Build a stream from a CatalogStreamConfig and run it.

    Parameters
    ----------
    config
        Config name, looked up in local/commands/model-catalog/stream/, or a path to a config file.
    as_json
        Print the resolution and every event as one line of JSON on stdout.
    """
    loaded = load_config(command_config_path(config, package=PACKAGE, command="stream"), CatalogStreamConfig)
    component = _resolve_model(resolve_component(loaded.model, CatalogModelConfig, package=PACKAGE, kind="model"))
    loaded = loaded.model_copy(update={"model": component})
    model = _build_model(component)
    model.stream_config(system_message=loaded.system_message, messages=loaded.messages, tools=loaded.tools)
    resolution = model.resolution
    if as_json:
        print(resolution.model_dump_json(), flush=True)
    else:
        _note(_summary(resolution))
    renderer = renderer_for(as_json=as_json)
    with open_run(
        runs_dir(), package=PACKAGE, command="stream", ref=config, config=loaded, argv=sys.argv, announce=sys.stderr
    ) as run:
        run.record(resolution)
        call = model.stream(system_message=loaded.system_message, messages=loaded.messages, tools=loaded.tools)
        async with aclosing(call) as events:
            async for event in events:
                run.record(event)
                renderer.render(event)


def _resolve_model(component: CatalogModelConfig) -> CatalogModelConfig:
    """The model component with its catalog component in place of the catalog's name."""
    if component.catalog is None:
        return component
    catalog_file = resolve_component(component.catalog, CatalogFile, package=PACKAGE, kind="catalog")
    return component.model_copy(update={"catalog": catalog_file})


def _build_model(component: CatalogModelConfig) -> service.CatalogModel:
    return _catalog(component.catalog).build_model(component)


MODEL_COMPONENT = Component(CatalogModelConfig, lambda config: _build_model(config).stream, _resolve_model)
"""The model components this package builds (`model-catalog:<name>` from other packages' configs):
a catalog model's `stream`, which streams a turn when called."""


def _data_dir() -> Path:
    return data_dir(PACKAGE)


def _catalog(ref: str | CatalogFile | None) -> Catalog:
    local = resolve_component(ref, CatalogFile, package=PACKAGE, kind="catalog") if ref is not None else None
    catalog = service.load_catalog(_data_dir(), local)
    age = catalog.age()
    if age > service.STALE_AFTER:
        _note(f"[catalog: models.dev was last checked {age // timedelta(days=1)} days ago; run `otter {PACKAGE} update`]")
    return catalog


def _summary(resolution: Resolution) -> str:
    """`[model-catalog: anthropic-messages (asked for) · thinking: medium → effort: high]`"""
    parts = [f"{resolution.protocol} ({resolution.protocol_reason})"]
    if resolution.thinking is not None:
        parts.append(f"thinking: {resolution.thinking.requested} → {_choice(resolution.thinking)}")
    return f"[{PACKAGE}: {' · '.join(parts)}]"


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

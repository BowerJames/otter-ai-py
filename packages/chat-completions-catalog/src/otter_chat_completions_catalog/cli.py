"""Thin CLI adapter for the catalog. The gateway mounts `app` as `otter chat-completions-catalog`.

- `update` refreshes the models.dev snapshot in local/chat-completions-catalog/data/.
- `list` and `show` read it; they and `stream` never touch the network for catalog data.
- `stream <name>` builds a stream from local/chat-completions-catalog/stream/<name>.yaml, prints
  how thinking was mapped, then streams and records exactly like `otter chat-completions stream`.

A config's `providers: <name>` applies local/chat-completions-catalog/providers/<name>.yaml over
the built-in provider settings.
"""

import json
import sys
from contextlib import aclosing
from datetime import timedelta
from pathlib import Path
from typing import Annotated

import cyclopts

from otter_chat_completions.render import renderer_for
from otter_chat_completions_catalog import service
from otter_chat_completions_catalog.config import THINKING_LEVELS, CatalogStreamConfig, ProvidersConfig
from otter_chat_completions_catalog.events import ThinkingChoice
from otter_chat_completions_catalog.service import Catalog, ModelInfo
from otter_core.config import config_path, load_config
from otter_core.paths import root_dir
from otter_core.runs.recorder import open_run, runs_dir

PACKAGE = "chat-completions-catalog"
LIST_LIMIT = 50

app = cyclopts.App(
    name=PACKAGE,
    help="Build chat completion streams from the models.dev catalog by provider, model and thinking level.",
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
    providers: str | None = None,
) -> None:
    """List models of the configured providers: id, thinking options, limits.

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
        Search every models.dev provider, not only configured ones.
    providers
        A local providers file to apply over the built-in provider settings.
    """
    catalog = _catalog(providers)
    scope = provider if provider else (None if all_providers else sorted(catalog.providers))
    found = catalog.models(
        providers=scope, search=search, tools=tools, reasoning=reasoning, include_deprecated=include_deprecated
    )
    for provider_id, model in found:
        print(_describe(provider_id, model))
    _note(f"{len(found)} models")


@app.command
def show(provider: str, model: str, *, providers: str | None = None) -> None:
    """Show one model, its provider's effective settings, and what each thinking level sends.

    Parameters
    ----------
    provider
        models.dev provider id.
    model
        models.dev model id.
    providers
        A local providers file to apply over the built-in provider settings.
    """
    catalog = _catalog(providers)
    info = catalog.model_info(provider, model)
    print(f"{provider}/{model}  {info.name}")
    print(f"  status: {info.status or 'active'}   released: {info.release_date or '?'}")
    print(f"  limits: {_tokens(info.limit.context)} context, {_tokens(info.limit.output)} output")
    print(f"  tools: {'yes' if info.tool_call else 'no'}   reasoning: {_thinking_options(info)}")
    config = catalog.providers.get(provider)
    if config is None:
        print(f"  provider {provider} is not configured, so streams can't be built for it")
        return
    print("  provider settings:")
    for line in json.dumps(config.model_dump(mode="json", exclude_none=True), indent=2).splitlines():
        print(f"    {line}")
    local = catalog.local.providers.get(provider)
    if local is not None:
        changed = ", ".join(sorted(local.model_dump(exclude_unset=True)))
        print(f"  from the local providers file: {changed}")
    print("  thinking levels:")
    for level in THINKING_LEVELS:
        _, choice = service.resolve_thinking(level, info, config.thinking, catalog.local.budget_tokens)
        print(f"    {level:<8} → {_choice(choice)}")


@app.command
async def stream(config: str, *, as_json: Annotated[bool, cyclopts.Parameter(name="--json")] = False) -> None:
    """Build a stream from a CatalogStreamConfig and run it.

    Parameters
    ----------
    config
        Config name, looked up in local/chat-completions-catalog/stream/, or a path to a config file.
    as_json
        Print the resolution and every event as one line of JSON on stdout.
    """
    loaded = load_config(config_path(config, package=PACKAGE, folder="stream"), CatalogStreamConfig)
    catalog = _catalog(loaded.providers)
    streamer = catalog.streamer(loaded.provider, loaded.model, loaded.thinking, loaded.overrides)
    resolution = streamer.resolution
    if as_json:
        print(resolution.model_dump_json(), flush=True)
    elif resolution.thinking is not None:
        _note(f"[thinking: {resolution.thinking.requested} → {_choice(resolution.thinking)}]")
    renderer = renderer_for(as_json=as_json)
    with open_run(
        runs_dir(), package=PACKAGE, command="stream", ref=config, config=loaded, argv=sys.argv, announce=sys.stderr
    ) as run:
        run.record(resolution)
        call = streamer(messages=loaded.messages, tools=loaded.tools, system_message=loaded.system_message)
        async with aclosing(call) as events:
            async for event in events:
                run.record(event)
                renderer.render(event)


def _data_dir() -> Path:
    return root_dir() / PACKAGE / "data"


def _catalog(providers: str | None) -> Catalog:
    local = (
        load_config(config_path(providers, package=PACKAGE, folder="providers"), ProvidersConfig)
        if providers is not None
        else None
    )
    catalog = service.load_catalog(_data_dir(), local)
    age = catalog.age()
    if age > service.STALE_AFTER:
        _note(f"[catalog: models.dev was last checked {age // timedelta(days=1)} days ago; run `otter {PACKAGE} update`]")
    return catalog


def _describe(provider_id: str, model: ModelInfo) -> str:
    flags = " ".join(flag for flag, on in (("tools", model.tool_call), ("deprecated", model.deprecated)) if on)
    name = f"{provider_id}/{model.id}"
    return (
        f"{name:<44} {_thinking_options(model):<34} "
        f"{_tokens(model.limit.context):>6} ctx {_tokens(model.limit.output):>6} out  {flags}"
    ).rstrip()


def _thinking_options(model: ModelInfo) -> str:
    if not model.reasoning:
        return "no"
    parts = []
    for option in model.reasoning_options or []:
        if option.type == "effort":
            parts.append(f"effort {'|'.join(option.values)}")
        elif option.type == "budget_tokens":
            parts.append(f"budget {option.min or '?'}-{option.max or '?'}")
        else:
            parts.append(option.type)
    return ", ".join(parts) or "yes (no options)"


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

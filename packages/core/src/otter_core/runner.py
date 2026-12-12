"""Run a component: build it once, apply actions to it in order, and record what happens.

    uv run otter <component> run --action <action> [--action <action> ...] [--json]

1. Load the component and every action, with every component they refer to, and check each
   against its factory's or method's signature. Mistakes stop here, before a run starts.
2. Start the run file with its starting conditions: the component and the actions, written out
   in full (see otter_core.runs.record).
3. Build the component, once. Check each action against the built instance: an action that
   doesn't fit it (no such method, arguments its signature refuses) is recorded as that
   action's error before any action runs.
4. Apply the actions in order to that same instance, observing what each call returns
   (otter_core.actions.observe). An exception is recorded, and stops the run.
5. Close the instance if it has aclose() or close(), whatever happened.

Output: each observation (an item, or a result that isn't None) is printed as one line of JSON
on stdout, with an `[action n: ...]` marker on stderr before each action. With --json, every
line of the run file is printed on stdout instead.
"""

import inspect
import json
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

import pydantic_core
from pydantic import BaseModel, JsonValue

from otter_core import actions as actions_module
from otter_core.actions import load_action
from otter_core.components import BuildContext, Factory, build, check, load_component, to_record
from otter_core.paths import ACTIONS_DIR, COMPONENTS_DIR
from otter_core.runs.record import (
    ActionFailed,
    ActionRecord,
    ActionResult,
    ActionStarted,
    ComponentBuilt,
    ComponentRecord,
    Item,
)
from otter_core.runs.recorder import open_run

__all__ = ["run_component"]


async def run_component(
    component: str,
    actions: Sequence[str],
    *,
    root: Path,
    runs: Path | None,
    argv: Sequence[str],
    as_json: bool,
    out: TextIO,
    err: TextIO,
    registry: Mapping[str, Factory] | None = None,
) -> None:
    """Build `component` (a reference or a path) and apply `actions` (each a reference or a path)
    to it in order, recording the run in `runs` (None: not recorded). `root` is the local root:
    references are found in its components/ and actions/ folders."""
    components_dir, actions_dir = root / COMPONENTS_DIR, root / ACTIONS_DIR
    node = load_component(component, components_dir=components_dir)
    loaded = [load_action(each, actions_dir=actions_dir, components_dir=components_dir) for each in actions]
    plan = check(node, registry)

    def echo(line: BaseModel) -> None:
        if as_json:
            print(line.model_dump_json(), file=out, flush=True)

    with open_run(runs, argv=argv, announce=err, echo=echo) as run:
        record = to_record(node)
        run.write(ComponentRecord(component=node.factory, config=_object(record["config"])))
        for number, action in enumerate(loaded, start=1):
            record = actions_module.to_record(action)
            run.write(ActionRecord(action=number, method=action.method, args=_object(record["args"])))

        context = BuildContext(root=root)
        started = time.perf_counter()
        try:
            instance = await build(plan, context)
        except BaseException as exc:
            run.write(_failed(None, exc, started))
            raise
        run.write(ComponentBuilt(type=type(instance).__name__, duration_seconds=_since(started)))
        try:
            calls = []
            for number, action in enumerate(loaded, start=1):
                checked = time.perf_counter()
                try:
                    calls.append(actions_module.prepare(instance, action, registry))
                except BaseException as exc:
                    run.write(_failed(number, exc, checked))
                    raise
            for number, (given, call) in enumerate(zip(actions, calls, strict=True), start=1):
                await _apply(number, given, call, run.write, context, as_json=as_json, out=out, err=err)
        finally:
            await _close(instance)


async def _apply(
    number: int,
    given: str,
    call: actions_module.Call,
    write: Callable[[BaseModel], None],
    context: BuildContext,
    *,
    as_json: bool,
    out: TextIO,
    err: TextIO,
) -> None:
    print(f"[action {number}: {given} · {call.action.method}]", file=err, flush=True)
    write(ActionStarted(action=number, at=datetime.now(UTC)))
    started = time.perf_counter()
    items = 0

    def on_item(item: object) -> None:
        nonlocal items
        items += 1
        value, text = _json(item)
        write(Item(action=number, at=datetime.now(UTC), value=value, repr=text))
        if not as_json:
            _print(value, text, out)

    try:
        result = await actions_module.observe(await actions_module.invoke(call, context), on_item)
    except BaseException as exc:
        write(_failed(number, exc, started))
        raise
    value, text = _json(result)
    write(ActionResult(action=number, value=value, repr=text, items=items, duration_seconds=_since(started)))
    if not as_json and result is not None:
        _print(value, text, out)


async def _close(instance: object) -> None:
    """Release what the instance holds (an HTTP client, a file), if it says how."""
    if inspect.isclass(instance):
        return
    for name in ("aclose", "close"):
        close = getattr(instance, name, None)
        if callable(close):
            closed = close()
            if inspect.isawaitable(closed):
                await closed
            return


def _json(value: object) -> tuple[JsonValue, str | None]:
    """`value` as JSON, or (None, its repr) when it can't be written as JSON."""
    try:
        if isinstance(value, BaseModel):
            jsonable: JsonValue = value.model_dump(mode="json")
        else:
            jsonable = pydantic_core.to_jsonable_python(value)
        json.dumps(jsonable)
    except (pydantic_core.PydanticSerializationError, TypeError, ValueError):
        return None, repr(value)
    return jsonable, None


def _print(value: JsonValue, text: str | None, out: TextIO) -> None:
    print(json.dumps(value, ensure_ascii=False) if text is None else text, file=out, flush=True)


def _failed(number: int | None, exc: BaseException, started: float) -> ActionFailed:
    return ActionFailed(action=number, type=type(exc).__name__, message=str(exc), duration_seconds=_since(started))


def _since(started: float) -> float:
    return round(time.perf_counter() - started, 6)


def _object(value: JsonValue) -> dict[str, JsonValue]:
    assert isinstance(value, dict)
    return value

"""Actions: one call of a method on a built instance, and how what it returns is observed.

An action file names a method and gives its arguments:

    # local/actions/model/stream-hello.yaml
    method: __call__                 # any public method; __call__ for something called directly
    args:                            # checked against the method's signature
      system_message: null
      messages: [{role: user, content: Hello}]

Methods whose names start with a single underscore are private and can't be called. Arguments
typed `Built[...]` take components, as a factory's do.

What a call returns decides how it is observed (`observe`): an awaitable is awaited, an async
iterator or a generator is iterated to the end (each item observed), anything else is the result.
"""

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from pydantic import JsonValue

from otter_core.components import (
    BuildContext,
    Factory,
    Signature,
    build_arguments,
    check_arguments,
    plain,
    resolve_tags,
    signature_of,
)
from otter_core.config import is_path, read_config_file, reference_path
from otter_core.errors import ConfigError

__all__ = ["Action", "Call", "invoke", "load_action", "observe", "prepare", "public_methods", "to_record"]


@dataclass(frozen=True)
class Action:
    """An action as written: the method's name and its arguments (plain data, with
    ComponentNodes where `!component` was)."""

    method: str
    args: dict[str, object]
    origin: str


def load_action(source: str | Path, *, actions_dir: Path, components_dir: Path) -> Action:
    """The action `source` names: a reference `a:b` (the file a/b.yaml in `actions_dir`) or a path
    to an action file. Components in its arguments are loaded from `components_dir`."""
    if isinstance(source, Path) or is_path(source):
        path = Path(source)
    else:
        path = reference_path(source, actions_dir, what="action")
    data = read_config_file(path)
    if unknown := sorted(set(data) - {"method", "args"}):
        raise ConfigError(f"{path}: unknown keys {', '.join(map(str, unknown))}; an action has `method` and `args`")
    method = data.get("method")
    if not isinstance(method, str) or not method:
        raise ConfigError(f"{path}: `method` must name the method to call, e.g. __call__")
    args = data.get("args") or {}
    if not isinstance(args, dict):
        raise ConfigError(f"{path}: `args` must be a mapping of the method's arguments")
    resolved = resolve_tags(args, origin=str(path), components_dir=components_dir, where="args")
    assert isinstance(resolved, dict)
    return Action(method=method, args={str(key): value for key, value in resolved.items()}, origin=str(path))


def to_record(action: Action) -> dict[str, JsonValue]:
    """The action written out in full, as run records keep it."""
    return {"method": action.method, "args": plain(action.args)}


@dataclass(frozen=True)
class Call:
    """An action checked against an instance: the bound method and its validated arguments
    (with a Plan in place of each component)."""

    action: Action
    target: Callable[..., object]
    signature: Signature
    arguments: dict[str, object]


def public_methods(instance: object) -> list[str]:
    """The methods an action may call on `instance`."""
    names = [name for name in dir(instance) if not name.startswith("_") and callable(getattr(instance, name, None))]
    return (["__call__"] if callable(instance) else []) + names


def prepare(instance: object, action: Action, registry: Mapping[str, Factory] | None = None) -> Call:
    """Check `action` against `instance`: the method exists and is public, and the arguments fit
    its signature. Nothing is called."""
    name = action.method
    where = f"{action.origin}: {type(instance).__name__}"
    if name.startswith("_") and not (name.startswith("__") and name.endswith("__") and len(name) > 4):
        raise ConfigError(f"{where}.{name} is private; actions call public methods only")
    if name == "__call__":
        if not callable(instance):
            raise ConfigError(f"{where} can't be called: methods are {', '.join(public_methods(instance)) or 'none'}")
        target: object = instance
    else:
        target = getattr(instance, name, None)
        if target is None:
            raise ConfigError(f"{where} has no method {name!r}: methods are {', '.join(public_methods(instance)) or 'none'}")
        if not callable(target):
            raise ConfigError(f"{where}.{name} is an attribute, not a method")
    assert callable(target)
    signature = signature_of(target, f"{type(instance).__name__}.{name}", allow_context=False)
    arguments = signature.validate(action.args, where=action.origin)
    return Call(action=action, target=target, signature=signature, arguments=check_arguments(arguments, registry))


async def invoke(call: Call, context: BuildContext) -> object:
    """Call the method, building any components in its arguments first. What it returns is not
    observed here: pass it to `observe`."""
    arguments = await build_arguments(call.arguments, context)
    return call.signature.call(call.target, arguments)


async def observe(returned: object, on_item: Callable[[object], None]) -> object:
    """Observe what a call returned, by what it is (not by how the method was defined):

    - an awaitable is awaited, and what it gives is observed in turn;
    - an async iterator is iterated to the end, then closed; each item goes to `on_item`;
    - a sync iterator (a generator) likewise; its return value is the result;
    - anything else, a list or None included, is the result.

    Returns the result (None for an async iterator). An exception from the call or while
    iterating propagates, after the items before it.
    """
    value = returned
    while inspect.isawaitable(value):
        value = await value
    if hasattr(value, "__anext__"):
        try:
            while True:
                try:
                    item = await value.__anext__()
                except StopAsyncIteration:
                    return None
                on_item(item)
        finally:
            if callable(close := getattr(value, "aclose", None)):
                await close()
    if hasattr(value, "__next__"):
        try:
            while True:
                try:
                    item = next(value)
                except StopIteration as stop:
                    result: object = stop.value
                    return result
                on_item(item)
        finally:
            if callable(close := getattr(value, "close", None)):
                close()
    return value

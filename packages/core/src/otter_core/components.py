"""Components: saved configurations of things the code defines, and the factories that build them.

A component file names a factory and gives its arguments:

    # local/components/scripted-model/fixed-stream/give-up.yaml
    component: scripted-model:fixed_stream     # <package>:<factory>
    config:                                    # the factory's arguments, checked against its signature
      events: [...]

Anywhere in a config, a value tagged `!component` is a component too: `!component a:b:c` is the
file local/components/a/b/c.yaml, and `!component {component: ..., config: ...}` one written
inline. In TOML and JSON, and in run records, the tag is written `{"!component": ...}`.

A factory is a function a package marks with `@factory` in the module its `otter.factories`
entry point names; its id is `<package>:<function name>`. Its parameters are what a component
may set, so its signature is the schema. A parameter that takes a built thing rather than data
is typed `Built[...]` and must be given a component. A keyword-only `context: BuildContext`
parameter receives what lies outside the config (the local root); it is never configured.

    node = load_component("scripted-model:model:repo-tour", components_dir=...)
    plan = check(node)                      # every factory found, every argument valid
    instance = await build(plan, context)   # nested components first; each build is fresh
"""

import difflib
import functools
import inspect
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, TypeVar

import pydantic_core
from pydantic import BaseModel, ConfigDict, Field, GetCoreSchemaHandler, GetJsonSchemaHandler, JsonValue
from pydantic import ValidationError, create_model
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import core_schema

from otter_core.config import COMPONENT_TAG, ComponentTag, is_path, read_config_file, reference_path
from otter_core.errors import ConfigError
from otter_core.paths import COMPONENTS_DIR, DATA_DIR
from otter_core.registry import FACTORIES_GROUP

__all__ = [
    "BuildContext",
    "Built",
    "ComponentNode",
    "Factory",
    "Plan",
    "Signature",
    "build",
    "build_arguments",
    "check",
    "check_arguments",
    "collect_factories",
    "component_schema",
    "factory",
    "load_component",
    "plain",
    "registered_factories",
    "resolve_tags",
    "signature_of",
    "to_record",
]

T = TypeVar("T")

_FACTORY_MARK = "__otter_factory__"
_FACTORY_ID = re.compile(r"^[a-z0-9][a-z0-9-]*:[A-Za-z_][A-Za-z0-9_]*$")


# --- Components as loaded ------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ComponentNode:
    """A component as written: which factory, and its arguments as plain data (with nested
    ComponentNodes where `!component` was). `origin` says where it was written, for errors."""

    factory: str
    config: dict[str, object]
    origin: str


def load_component(source: str | Path, *, components_dir: Path) -> ComponentNode:
    """The component `source` names: a reference `a:b:c` (the file a/b/c.yaml in `components_dir`)
    or a path to a component file. Every `!component` in it is loaded too."""
    if isinstance(source, Path) or is_path(source):
        path = Path(source)
    else:
        path = reference_path(source, components_dir, what="component")
    return _load_file(path, components_dir, ())


def _load_file(path: Path, components_dir: Path, stack: tuple[Path, ...]) -> ComponentNode:
    resolved = path.resolve()
    if resolved in stack:
        cycle = " -> ".join(str(each) for each in (*stack[stack.index(resolved) :], resolved))
        raise ConfigError(f"components refer to each other in a cycle: {cycle}")
    return _node(read_config_file(path), str(path), components_dir, (*stack, resolved), where="")


def _node(data: object, origin: str, components_dir: Path, stack: tuple[Path, ...], *, where: str) -> ComponentNode:
    at = f"{origin} ({where})" if where else origin
    if not isinstance(data, dict):
        raise ConfigError(f"{at}: a component is a mapping with `component` and `config`")
    if unknown := sorted(set(data) - {"component", "config"}):
        raise ConfigError(f"{at}: unknown keys {', '.join(map(str, unknown))}; a component has `component` and `config`")
    factory_id = data.get("component")
    if not isinstance(factory_id, str) or not _FACTORY_ID.fullmatch(factory_id):
        raise ConfigError(f"{at}: `component` must name a factory as <package>:<factory>, e.g. scripted-model:fixed_stream")
    config = data.get("config") or {}
    if not isinstance(config, dict):
        raise ConfigError(f"{at}: `config` must be a mapping of the factory's arguments")
    prefix = f"{where}.config" if where else "config"
    resolved = {
        str(key): resolve_tags(value, origin=origin, components_dir=components_dir, stack=stack, where=f"{prefix}.{key}")
        for key, value in config.items()
    }
    return ComponentNode(factory=factory_id, config=resolved, origin=at)


def resolve_tags(
    value: object, *, origin: str, components_dir: Path, stack: tuple[Path, ...] = (), where: str = ""
) -> object:
    """`value` with every ComponentTag loaded as a ComponentNode: a reference from its file in
    `components_dir`, a mapping as a component written inline."""
    if isinstance(value, ComponentTag):
        if isinstance(value.value, str):
            path = reference_path(value.value, components_dir, what="component")
            return _load_file(path, components_dir, stack)
        if isinstance(value.value, dict):
            return _node(value.value, origin, components_dir, stack, where=where)
        raise ConfigError(f"{origin} ({where}): {COMPONENT_TAG} takes a reference or a mapping")
    if isinstance(value, dict):
        return {
            key: resolve_tags(item, origin=origin, components_dir=components_dir, stack=stack, where=f"{where}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            resolve_tags(item, origin=origin, components_dir=components_dir, stack=stack, where=f"{where}[{index}]")
            for index, item in enumerate(value)
        ]
    return value


def to_record(node: ComponentNode) -> dict[str, JsonValue]:
    """The component written out in full, as run records keep it: nested components inline as
    `{"!component": {...}}`, and no file names, since files can change."""
    return {"component": node.factory, "config": plain(node.config)}


def plain(value: object) -> JsonValue:
    """Loaded config data as JSON, components written out by `to_record`."""
    if isinstance(value, ComponentNode):
        return {COMPONENT_TAG: to_record(value)}
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    if value is None or isinstance(value, str | int | float | bool):
        return value
    try:  # YAML gives dates and times as such
        jsonable: JsonValue = pydantic_core.to_jsonable_python(value)
    except pydantic_core.PydanticSerializationError:
        return str(value)
    return jsonable


# --- Built: parameters that take components ------------------------------------------------


class _BuiltMarker:
    """Accepts a component where a built thing is expected; the framework builds it first."""

    def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
        return core_schema.no_info_plain_validator_function(_require_component)

    def __get_pydantic_json_schema__(
        self, schema: core_schema.CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        return {
            "description": (
                "A component: `!component <reference>` (a file under local/components/) or "
                "`!component {component: <package>:<factory>, config: {...}}`."
            )
        }


def _require_component(value: object) -> object:
    if isinstance(value, ComponentNode | Plan):
        return value
    raise ValueError(
        "expected a component: `!component <reference>` or `!component {component: <package>:<factory>, config: ...}`"
    )


Built = Annotated[T, _BuiltMarker()]
"""A factory or method parameter that takes a built thing: `streams: list[Built[Model]]`. In a
config it must be given a component, which is built (fresh) and passed in."""


# --- Signatures ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Signature:
    """A callable's parameters as a pydantic model, so a config can be checked against them."""

    model: type[BaseModel]
    fields: dict[str, str]
    """Parameter name -> the model's field name (they differ only to dodge BaseModel's own names)."""
    positional: tuple[str, ...]
    """Positional-only parameters, in order."""
    takes_context: bool

    def validate(self, arguments: Mapping[str, object], *, where: str) -> dict[str, object]:
        """The arguments, validated and with defaults filled in, by parameter name."""
        try:
            validated = self.model.model_validate(dict(arguments))
        except ValidationError as exc:
            raise ConfigError(f"{where}: {exc}") from exc
        return {name: getattr(validated, field) for name, field in self.fields.items()}

    def call(self, function: Callable[..., object], arguments: Mapping[str, object]) -> object:
        keywords = dict(arguments)
        return function(*(keywords.pop(name) for name in self.positional), **keywords)


def signature_of(function: Callable[..., object], title: str, *, allow_context: bool = True) -> Signature:
    """The parameters of `function` as a Signature. With `allow_context`, a keyword-only
    `context` parameter is left out: the framework supplies it."""
    try:
        parameters = inspect.signature(function, eval_str=True).parameters
    except (TypeError, ValueError, NameError) as exc:
        raise ConfigError(f"{title}: its parameters can't be inspected ({exc})") from exc
    fields: dict[str, Any] = {}
    names: dict[str, str] = {}
    positional: list[str] = []
    takes_context = False
    for parameter in parameters.values():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            raise ConfigError(f"{title} takes *{parameter.name}; only named parameters can be given in a config")
        if allow_context and parameter.name == "context" and parameter.kind is parameter.KEYWORD_ONLY:
            takes_context = True
            continue
        annotation = Any if parameter.annotation is parameter.empty else parameter.annotation
        default = ... if parameter.default is parameter.empty else parameter.default
        field = parameter.name
        if hasattr(BaseModel, field) or field.startswith("_"):
            field = f"p_{field.lstrip('_')}"
            fields[field] = (annotation, Field(default, alias=parameter.name))
        else:
            fields[field] = (annotation, default)
        names[parameter.name] = field
        if parameter.kind is parameter.POSITIONAL_ONLY:
            positional.append(parameter.name)
    config = ConfigDict(
        extra="forbid", arbitrary_types_allowed=True, hide_input_in_errors=True, protected_namespaces=()
    )
    model = create_model(title, __config__=config, **fields)
    return Signature(model=model, fields=names, positional=tuple(positional), takes_context=takes_context)


# --- Factories -----------------------------------------------------------------------------


def factory[F: Callable[..., object]](function: F) -> F:
    """Mark `function` as a factory: components can build it as `<package>:<function name>`,
    where `<package>` is the `otter.factories` entry point naming its module."""
    setattr(function, _FACTORY_MARK, True)
    return function


class Factory:
    """A registered factory: its id, the function, and its signature (worked out when needed)."""

    def __init__(self, id: str, function: Callable[..., object]) -> None:
        self.id = id
        self.function = function

    @functools.cached_property
    def signature(self) -> Signature:
        return signature_of(self.function, self.id)

    @property
    def description(self) -> str | None:
        return inspect.getdoc(self.function)

    def __repr__(self) -> str:
        return f"Factory({self.id!r})"


def collect_factories(package: str, module: ModuleType) -> dict[str, Factory]:
    """The `@factory` functions defined in `module`, by id. Factories it merely imports are left
    to the package that defines them."""
    found: dict[str, Factory] = {}
    for name, obj in vars(module).items():
        if getattr(obj, _FACTORY_MARK, False) is True and getattr(obj, "__module__", None) == module.__name__:
            found[f"{package}:{name}"] = Factory(f"{package}:{name}", obj)
    return found


@functools.cache
def registered_factories() -> Mapping[str, Factory]:
    """Every factory the installed packages register through `otter.factories`."""
    found: dict[str, Factory] = {}
    for ep in entry_points(group=FACTORIES_GROUP):
        module = ep.load()
        if not isinstance(module, ModuleType):
            raise TypeError(f"{FACTORIES_GROUP} entry point {ep.name!r} must name a module, got {ep.value!r}")
        found.update(collect_factories(ep.name, module))
    return found


def component_schema(found: Factory) -> dict[str, Any]:
    """The JSON Schema of a component file for `found`: its id, and its arguments as `config`."""
    config = found.signature.model.model_json_schema()
    definitions = config.pop("$defs", None)
    config.pop("title", None)
    schema: dict[str, Any] = {
        "title": found.id,
        "type": "object",
        "properties": {"component": {"const": found.id}, "config": config},
        "required": ["component"],
        "additionalProperties": False,
    }
    if found.description:
        schema["description"] = found.description
    if definitions:
        schema["$defs"] = definitions
    return schema


# --- Checking and building -----------------------------------------------------------------


@dataclass(frozen=True)
class BuildContext:
    """What a factory may need from outside its config. Ask for it as a keyword-only
    `context: BuildContext` parameter; it is never written in a component."""

    root: Path
    """The local root directory."""

    def data_dir(self, package: str) -> Path:
        """Where `package` keeps the data its commands fetch: `<root>/data/<package>`."""
        return self.root / DATA_DIR / package


@dataclass(frozen=True, eq=False)
class Plan:
    """A checked component: its factory and validated arguments, with a Plan in place of each
    nested component. Building it calls the factories."""

    factory: Factory
    arguments: dict[str, object]
    node: ComponentNode


def check(node: ComponentNode, registry: Mapping[str, Factory] | None = None) -> Plan:
    """Find the factory of `node` and every nested component, and validate their arguments,
    without building anything."""
    registry = registered_factories() if registry is None else registry
    found = registry.get(node.factory)
    if found is None:
        close = difflib.get_close_matches(node.factory, list(registry), n=3)
        hint = f"; did you mean {' or '.join(close)}?" if close else f"; registered: {', '.join(sorted(registry)) or 'none'}"
        raise ConfigError(f"{node.origin}: no factory {node.factory!r}{hint}")
    arguments = found.signature.validate(node.config, where=node.origin)
    return Plan(factory=found, arguments=check_arguments(arguments, registry), node=node)


def check_arguments(arguments: dict[str, object], registry: Mapping[str, Factory] | None = None) -> dict[str, object]:
    """Validated `arguments` with every component in them checked: a Plan in its place."""
    planned = _replace(arguments, lambda node: check(node, registry))
    assert isinstance(planned, dict)
    return planned


async def build(plan: Plan, context: BuildContext) -> object:
    """Build `plan`: its nested components first, each a fresh instance, then its own factory."""
    arguments = await build_arguments(plan.arguments, context)
    if plan.factory.signature.takes_context:
        arguments["context"] = context
    built = plan.factory.signature.call(plan.factory.function, arguments)
    if inspect.isawaitable(built):
        built = await built
    return built



async def build_component[T](source: str | Path, expected: type[T], *, root: Path, what: str) -> T:
    """Load, check and build the component `source` names (a reference below `<root>/components/`,
    or a path) and check it built a `expected`. For utility commands that take a component, such as
    `otter model-catalog list --catalog <component>`; `what` names it in the error otherwise."""
    built = await build(check(load_component(source, components_dir=root / COMPONENTS_DIR)), BuildContext(root=root))
    if not isinstance(built, expected):
        raise ConfigError(f"{source}: {what} must be a component that builds a {expected.__name__}, not {type(built).__name__}")
    return built

async def build_arguments(arguments: dict[str, object], context: BuildContext) -> dict[str, object]:
    """`arguments` with every Plan in them built."""
    plans: list[Plan] = []
    _replace(arguments, lambda plan: plans.append(plan), kind=Plan)
    instances = {id(plan): await build(plan, context) for plan in plans}
    replaced = _replace(arguments, lambda plan: instances[id(plan)], kind=Plan)
    assert isinstance(replaced, dict)
    return replaced


def _replace(value: object, function: Callable[[Any], object], *, kind: type = ComponentNode) -> object:
    """`value` with every `kind` in it (through dicts, lists, tuples and pydantic models)
    replaced by `function(it)`. Unchanged parts are returned as they are."""
    if isinstance(value, kind):
        return function(value)
    if isinstance(value, dict):
        return {key: _replace(item, function, kind=kind) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace(item, function, kind=kind) for item in value]
    if isinstance(value, tuple):
        return tuple(_replace(item, function, kind=kind) for item in value)
    if isinstance(value, BaseModel):
        updates = {
            name: _replace(getattr(value, name), function, kind=kind)
            for name in type(value).model_fields
            if _contains(getattr(value, name), kind)
        }
        return value.model_copy(update=updates) if updates else value
    return value


def _contains(value: object, kind: type) -> bool:
    if isinstance(value, kind):
        return True
    if isinstance(value, dict):
        return any(_contains(item, kind) for item in value.values())
    if isinstance(value, list | tuple):
        return any(_contains(item, kind) for item in value)
    if isinstance(value, BaseModel):
        return any(_contains(getattr(value, name), kind) for name in type(value).model_fields)
    return False

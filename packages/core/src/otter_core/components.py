"""Components owned by other packages, named from a config as `<package>:<name>` or written inline.

A package registers each kind of component it builds as an `otter.components` entry point named
`<package>.<kind>`, pointing at a `Component`: the config model plus how to build it. A config
field that takes another package's component is typed `ComponentRef`:

    model: model-catalog:glm-chat           # local/components/model-catalog/model/glm-chat.yaml
    model: {model-stream: {protocol: ...}}  # inline: the package, then that component's settings

The consumer's `cli.py` resolves it with `resolve(ref, kind=...)`, which loads the settings, checks
them with the owning package's config model, and has that package build them. The consumer owns
the type of what it gets (agent-loop's Model, its Tools) and checks what it is handed.

Registered components are loaded only when one is resolved, so the gateway stays fast.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from pathlib import Path
from typing import Annotated, Any

from pydantic import AfterValidator, Field, JsonValue, ValidationError

from otter_core.config import SUPPORTED_SUFFIXES, BaseConfig, component_config_path, load_config
from otter_core.errors import ConfigError
from otter_core.paths import COMPONENTS_DIR, resolve_root
from otter_core.registry import COMPONENTS_GROUP

__all__ = ["Component", "ComponentRef", "ResolvedComponent", "registered", "resolve"]


def _one_package(value: dict[str, dict[str, JsonValue]]) -> dict[str, dict[str, JsonValue]]:
    if len(value) != 1:
        raise ValueError("an inline component is one key, the package that builds it, mapped to its settings")
    return value


ComponentRef = (
    Annotated[str, Field(min_length=1)] | Annotated[dict[str, dict[str, JsonValue]], AfterValidator(_one_package)]
)
"""Another package's component: `<package>:<name>` (or `<package>:<path>`), or written inline as
`{<package>: {settings}}`."""


@dataclass(frozen=True)
class Component[ConfigT: BaseConfig]:
    """A kind of component a package builds. `resolve` replaces references inside the settings
    with what they name (so a run record holds the settings used); `build` makes the object."""

    config: type[ConfigT]
    build: Callable[[ConfigT], object]
    resolve: Callable[[ConfigT], ConfigT] = field(default=lambda config: config)


@dataclass(frozen=True)
class ResolvedComponent:
    """A component found, checked and built."""

    package: str
    kind: str
    config: BaseConfig
    built: object

    def inline(self) -> dict[str, dict[str, JsonValue]]:
        """The component written inline, as given (defaults left out): what a run record keeps."""
        return {self.package: self.config.model_dump(mode="json", exclude_unset=True)}


def registered() -> dict[str, Component[Any]]:
    """Every registered component kind, by `<package>.<kind>`."""
    found: dict[str, Component[Any]] = {}
    for ep in entry_points(group=COMPONENTS_GROUP):
        component = ep.load()
        if not isinstance(component, Component):
            raise TypeError(f"{COMPONENTS_GROUP} entry point {ep.name!r} must name a Component, got {type(component)}")
        found[ep.name] = component
    return found


def resolve(
    ref: str | Mapping[str, Mapping[str, JsonValue]],
    *,
    kind: str,
    registry: Mapping[str, Component[Any]] | None = None,
    root: Path | None = None,
) -> ResolvedComponent:
    """Find, check and build the `kind` component `ref` names. `registry` defaults to every
    registered component kind; `root` to the local root."""
    registry = registered() if registry is None else registry
    if isinstance(ref, str):
        if ":" not in ref:
            raise ConfigError(_bare_name(ref, kind, registry, root))
        package, name = ref.split(":", 1)
        component = _component(package, kind, registry)
        path = component_config_path(name, package=package, kind=kind, root=root)
        config = load_config(path, component.config)
    else:
        [(package, settings)] = ref.items()
        component = _component(package, kind, registry)
        try:
            config = component.config.model_validate(settings)
        except ValidationError as exc:
            raise ConfigError(f"inline {package} {kind}: {exc}") from exc
    config = component.resolve(config)
    return ResolvedComponent(package, kind, config, component.build(config))


def _component(package: str, kind: str, registry: Mapping[str, Component[Any]]) -> Component[Any]:
    component = registry.get(f"{package}.{kind}")
    if component is None:
        builders = ", ".join(_packages_building(kind, registry)) or "none"
        raise ConfigError(f"package {package!r} builds no {kind} components; packages that do: {builders}")
    return component


def _packages_building(kind: str, registry: Mapping[str, Component[Any]]) -> list[str]:
    return sorted(name.rsplit(".", 1)[0] for name in registry if name.rsplit(".", 1)[1] == kind)


def _bare_name(name: str, kind: str, registry: Mapping[str, Component[Any]], root: Path | None) -> str:
    base = (root if root is not None else resolve_root().path) / COMPONENTS_DIR
    having = [
        f"{package}:{name}"
        for package in _packages_building(kind, registry)
        if any((base / package / kind / f"{name}{suffix}").is_file() for suffix in SUPPORTED_SUFFIXES)
    ]
    hint = f"did you mean {' or '.join(having)}?" if having else f"packages that build them: {', '.join(_packages_building(kind, registry)) or 'none'}"
    return f"{kind} {name!r} must say which package builds it, as <package>:{name}; {hint}"

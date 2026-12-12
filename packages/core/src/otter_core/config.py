"""Config models, secret references, and reading config files in any supported format.

A config file is YAML (preferred), TOML or JSON. In any of them a value may be a component: in
YAML written with the `!component` tag, in every format as a one-key mapping `{"!component": ...}`
(the form run records use). Reading a file gives plain data with `ComponentTag`s where those
are; otter_core.components turns them into components.
"""

import json
import os
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, SecretStr, ValidationError, WithJsonSchema

from otter_core.errors import ConfigError

__all__ = [
    "COMPONENT_TAG",
    "ENV_REFERENCE_PATTERN",
    "SUPPORTED_SUFFIXES",
    "AbsolutePath",
    "BaseConfig",
    "ComponentTag",
    "ConfigError",
    "EnvSecret",
    "is_path",
    "load_config",
    "read_config_file",
    "reference_path",
]


class BaseConfig(BaseModel):
    """Base class for every otter config model.

    Unknown keys are errors, so a typo in a config file fails loudly instead of being
    ignored; configs are immutable once loaded; and validation errors never echo the
    offending value, so a misplaced secret can't leak into an error message.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


# --- Secrets -------------------------------------------------------------------------------

ENV_REFERENCE_PATTERN = r"^\$\{[A-Z_][A-Z0-9_]*\}$"
_ENV_REFERENCE = re.compile(ENV_REFERENCE_PATTERN)


def _resolve_env_reference(value: object) -> object:
    if not isinstance(value, str):
        return value  # a SecretStr built in code passes through; anything else fails SecretStr validation
    if _ENV_REFERENCE.fullmatch(value) is None:
        raise ValueError(
            "must reference an environment variable, like ${API_KEY}; put the value itself in local/.env"
        )
    name = value[2:-1]
    resolved = os.environ.get(name)
    if not resolved:
        raise ValueError(f"environment variable {name} is not set; add it to local/.env or export it")
    return resolved


EnvSecret = Annotated[
    SecretStr,
    BeforeValidator(_resolve_env_reference),
    WithJsonSchema({"type": "string", "pattern": ENV_REFERENCE_PATTERN}),
]
"""A secret config field. In a config file its value must be an environment variable
reference such as `${OPENROUTER_API_KEY}`, never the secret itself; loading resolves it
from the environment (local/.env is loaded at startup) into a SecretStr, which masks
itself when printed. Call `.get_secret_value()` only at the point of use."""


# --- Paths ---------------------------------------------------------------------------------


def _require_absolute(path: Path) -> Path:
    if not path.is_absolute():
        raise ValueError("must be an absolute path: a relative one would depend on where the command runs")
    return path


AbsolutePath = Annotated[Path, AfterValidator(_require_absolute)]
"""A path in a config. It must be absolute, so a component means the same thing wherever it is
built from."""


# --- Reading files -------------------------------------------------------------------------

COMPONENT_TAG = "!component"


@dataclass(frozen=True)
class ComponentTag:
    """A value tagged `!component`: a reference to a component file (a string) or a component
    written inline (a mapping with `component` and `config`)."""

    value: object


class _Loader(yaml.SafeLoader):
    """yaml.safe_load, plus the `!component` tag."""


def _construct_component(loader: yaml.SafeLoader, node: yaml.Node) -> ComponentTag:
    if isinstance(node, yaml.ScalarNode):
        return ComponentTag(loader.construct_scalar(node))
    if isinstance(node, yaml.MappingNode):
        return ComponentTag(loader.construct_mapping(node, deep=True))
    raise yaml.constructor.ConstructorError(
        None, None, f"{COMPONENT_TAG} takes a reference or a mapping, not a list", node.start_mark
    )


_Loader.add_constructor(COMPONENT_TAG, _construct_component)


def _yaml(text: str) -> object:
    return yaml.load(text, Loader=_Loader)  # noqa: S506 - a SafeLoader subclass


_PARSERS: dict[str, Callable[[str], object]] = {
    ".yaml": _yaml,
    ".yml": _yaml,
    ".toml": tomllib.loads,
    ".json": json.loads,
}

SUPPORTED_SUFFIXES: tuple[str, ...] = tuple(_PARSERS)


def _tags(value: object) -> object:
    """`{"!component": x}` as a ComponentTag, anywhere: the tag's form in formats without tags."""
    if isinstance(value, dict):
        if len(value) == 1 and COMPONENT_TAG in value:
            return ComponentTag(_tags(value[COMPONENT_TAG]))
        return {key: _tags(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_tags(item) for item in value]
    if isinstance(value, ComponentTag):
        return ComponentTag(_tags(value.value))
    return value


def read_config_file(path: str | Path) -> dict[str, object]:
    """The mapping in the config file at `path`, parsed by its suffix, with ComponentTags where
    components are. Raises ConfigError naming the file."""
    path = Path(path)
    parser = _PARSERS.get(path.suffix.lower())
    if parser is None:
        supported = ", ".join(SUPPORTED_SUFFIXES)
        raise ConfigError(f"{path}: unsupported config format {path.suffix!r}; expected one of {supported}")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read config: {exc.strerror}") from exc
    try:
        data = _tags(parser(text))
    except (yaml.YAMLError, tomllib.TOMLDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"{path}: invalid syntax: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    return data


def load_config[ConfigT: BaseModel](path: str | Path, model: type[ConfigT]) -> ConfigT:
    """Read the config file at `path` and validate it as `model`. For data files a package reads
    itself (model-catalog's providers); components and actions are loaded by their own modules."""
    data = read_config_file(path)
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


# --- References ----------------------------------------------------------------------------

_PART = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


def is_path(source: str) -> bool:
    """Whether `source` (from a command line) is a file path rather than a reference: it has a
    path separator or ends in a config suffix."""
    as_path = Path(source)
    return len(as_path.parts) > 1 or as_path.suffix.lower() in SUPPORTED_SUFFIXES


def reference_path(reference: str, folder: Path, *, what: str = "config") -> Path:
    """The file a reference names: `a:b:c` is `<folder>/a/b/c.<suffix>`, for exactly one supported
    suffix. The parts are the file's path below `folder`; no structure is prescribed."""
    parts = reference.split(":")
    if not all(_PART.fullmatch(part) and part not in {".", ".."} for part in parts):
        raise ConfigError(
            f"{what} reference {reference!r} is not valid: write it as folder:folder:file, each part "
            "letters, digits, '_', '-' or '.'"
        )
    stem = folder.joinpath(*parts)
    found = [stem.with_name(stem.name + suffix) for suffix in SUPPORTED_SUFFIXES]
    found = [path for path in found if path.is_file()]
    if len(found) == 1:
        return found[0]
    if found:
        names = ", ".join(path.name for path in found)
        raise ConfigError(f"{what} {reference!r} is ambiguous in {stem.parent}: {names}; keep only one")
    raise ConfigError(f"no {what} {reference!r}: {stem}.yaml does not exist ({_nearby(stem, folder)})")


def _nearby(stem: Path, folder: Path) -> str:
    """What is in the folder the reference pointed into, as references, to help fix a typo."""
    directory = stem.parent
    if not directory.is_dir():
        return f"no folder {directory}"
    prefix = ":".join(directory.relative_to(folder).parts)
    names = sorted(
        {
            f"{prefix}:{path.stem}" if prefix else path.stem
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        }
        | {
            f"{prefix}:{path.name}:..." if prefix else f"{path.name}:..."
            for path in directory.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        }
    )
    return f"there: {', '.join(names)}" if names else f"{directory} is empty"

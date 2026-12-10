"""Config models, secret references, config name resolution and multi-format loading."""

import json
import os
import re
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, SecretStr, ValidationError, WithJsonSchema

from otter_core.errors import ConfigError
from otter_core.paths import COMMANDS_DIR, COMPONENTS_DIR, resolve_root

__all__ = [
    "ENV_REFERENCE_PATTERN",
    "SUPPORTED_SUFFIXES",
    "BaseConfig",
    "ConfigError",
    "EnvSecret",
    "command_config_path",
    "component_config_path",
    "load_config",
    "resolve_component",
]


class BaseConfig(BaseModel):
    """Base class for every otter config.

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


# --- Loading -------------------------------------------------------------------------------

_PARSERS: dict[str, Callable[[str], object]] = {
    ".yaml": yaml.safe_load,
    ".yml": yaml.safe_load,
    ".toml": tomllib.loads,
    ".json": json.loads,
}

SUPPORTED_SUFFIXES: tuple[str, ...] = tuple(_PARSERS)


def command_config_path(ref: str, *, package: str, command: str, root: Path | None = None) -> Path:
    """Locate the input config `ref` names for `otter <package> <command> <ref>`.

    A ref that contains a path separator or ends in a supported suffix is a path and is
    returned as given. Otherwise it is a name, found as
    `<local root>/commands/<package>/<command>/<ref>.<suffix>` for exactly one supported suffix.
    """
    return _named_config(ref, lambda base: base / COMMANDS_DIR / package / command, root)


def component_config_path(ref: str, *, package: str, kind: str, root: Path | None = None) -> Path:
    """Locate the component config `ref` names: the settings for building one dependency of a
    command (a model, a catalog layer), found as `<local root>/components/<package>/<kind>/`.
    Paths are told from names as in `command_config_path`."""
    return _named_config(ref, lambda base: base / COMPONENTS_DIR / package / kind, root)


def _named_config(ref: str, folder: Callable[[Path], Path], root: Path | None) -> Path:
    as_path = Path(ref)
    if len(as_path.parts) > 1 or as_path.suffix.lower() in SUPPORTED_SUFFIXES:
        return as_path
    directory = folder(root if root is not None else resolve_root().path)
    matches = [directory / f"{ref}{suffix}" for suffix in SUPPORTED_SUFFIXES]
    found = [path for path in matches if path.is_file()]
    if len(found) == 1:
        return found[0]
    if found:
        names = ", ".join(path.name for path in found)
        raise ConfigError(f"config {ref!r} is ambiguous in {directory}: {names}; keep only one")
    available = sorted(
        {path.stem for path in directory.iterdir() if path.suffix.lower() in SUPPORTED_SUFFIXES}
        if directory.is_dir()
        else set()
    )
    hint = f"available: {', '.join(available)}" if available else "no configs there yet"
    raise ConfigError(f"no config named {ref!r} in {directory} ({hint})")


def load_config[ConfigT: BaseConfig](path: str | Path, model: type[ConfigT]) -> ConfigT:
    """Read the config file at `path`, choosing the parser by its suffix, and validate it as `model`."""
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
        data = parser(text)
    except (yaml.YAMLError, tomllib.TOMLDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"{path}: invalid syntax: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def resolve_component[ConfigT: BaseConfig](
    value: str | ConfigT, model: type[ConfigT], *, package: str, kind: str, root: Path | None = None
) -> ConfigT:
    """The component a config field gives: written inline it is returned as is; a name or a path
    is found by `component_config_path` and loaded as `model`. Resolve components in `cli.py`,
    so services are handed the loaded settings (or what they build)."""
    if isinstance(value, str):
        return load_config(component_config_path(value, package=package, kind=kind, root=root), model)
    return value

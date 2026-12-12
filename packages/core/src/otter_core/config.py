"""Config models, secret references, and reading a package's own data files.

A data file is YAML (preferred), TOML or JSON; `load_config` reads one and validates it.
"""

import json
import os
import re
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, SecretStr, ValidationError, WithJsonSchema

from otter_core.errors import ConfigError

__all__ = [
    "ENV_REFERENCE_PATTERN",
    "SUPPORTED_SUFFIXES",
    "AbsolutePath",
    "BaseConfig",
    "ConfigError",
    "EnvSecret",
    "load_config",
    "read_config_file",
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
            "must reference an environment variable, like ${API_KEY}; set the value itself in the environment"
        )
    name = value[2:-1]
    resolved = os.environ.get(name)
    if not resolved:
        raise ValueError(f"environment variable {name} is not set")
    return resolved


EnvSecret = Annotated[
    SecretStr,
    BeforeValidator(_resolve_env_reference),
    WithJsonSchema({"type": "string", "pattern": ENV_REFERENCE_PATTERN}),
]
"""A secret config field. In a config file its value must be an environment variable
reference such as `${OPENROUTER_API_KEY}`, never the secret itself; loading resolves it
from the process's environment into a SecretStr, which masks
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


def _yaml(text: str) -> object:
    return yaml.safe_load(text)


_PARSERS: dict[str, Callable[[str], object]] = {
    ".yaml": _yaml,
    ".yml": _yaml,
    ".toml": tomllib.loads,
    ".json": json.loads,
}

SUPPORTED_SUFFIXES: tuple[str, ...] = tuple(_PARSERS)


def read_config_file(path: str | Path) -> dict[str, object]:
    """The mapping in the config file at `path`, parsed by its suffix. Raises ConfigError naming
    the file."""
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
    return data


def load_config[ConfigT: BaseModel](path: str | Path, model: type[ConfigT]) -> ConfigT:
    """Read the config file at `path` and validate it as `model`: data files a package reads
    itself, such as model-catalog's providers."""
    data = read_config_file(path)
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"{path}: {exc}") from exc

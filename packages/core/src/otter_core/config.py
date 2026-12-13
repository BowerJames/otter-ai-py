"""Config models, and reading a package's own data files.

A data file is YAML (preferred), TOML or JSON; `load_config` reads one and validates it.
"""

import json
import tomllib
from collections.abc import Callable
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from otter_core.errors import ConfigError

__all__ = [
    "SUPPORTED_SUFFIXES",
    "BaseConfig",
    "ConfigError",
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

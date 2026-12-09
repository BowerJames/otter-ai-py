"""Config base class and a loader that reads any supported file format into a config model."""

import json
import tomllib
from collections.abc import Callable
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from otter_core.errors import ConfigError

__all__ = ["SUPPORTED_SUFFIXES", "BaseConfig", "ConfigError", "load_config"]


class BaseConfig(BaseModel):
    """Base class for every otter config.

    Unknown keys are errors, so a typo in a config file fails loudly instead of being
    ignored, and configs are immutable once loaded.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)


_PARSERS: dict[str, Callable[[str], object]] = {
    ".yaml": yaml.safe_load,
    ".yml": yaml.safe_load,
    ".toml": tomllib.loads,
    ".json": json.loads,
}

SUPPORTED_SUFFIXES: tuple[str, ...] = tuple(_PARSERS)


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

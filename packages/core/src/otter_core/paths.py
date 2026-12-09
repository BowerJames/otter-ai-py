"""The local root directory: where otter commands keep local, untracked working files.

Resolution, first match wins:

1. The OTTER_ROOT environment variable (relative paths resolve against the working directory).
2. `root` in the `[tool.otter]` table of the nearest pyproject.toml at or above the working
   directory (relative paths resolve against that pyproject.toml's directory).

Otherwise RootNotConfiguredError. In this repo, pyproject.toml sets `root = "local"`, a
gitignored directory, so commands work from anywhere inside the repo with no setup.
"""

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from otter_core.errors import ConfigError, RootNotConfiguredError

__all__ = ["ROOT_ENV_VAR", "ResolvedRoot", "find_otter_setting", "resolve_root", "root_dir"]

ROOT_ENV_VAR = "OTTER_ROOT"


@dataclass(frozen=True)
class ResolvedRoot:
    path: Path
    source: str
    """Where the path came from, for diagnostics: the env var name or the pyproject.toml path."""


def find_otter_setting(key: str, start: Path) -> tuple[object, Path] | None:
    """`[tool.otter] <key>` from the nearest pyproject.toml at or above `start` that sets it.

    Returns the value and that pyproject.toml's path, or None if no such file sets the key.
    """
    for directory in (start, *start.parents):
        pyproject = directory / "pyproject.toml"
        if not pyproject.is_file():
            continue
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{pyproject}: invalid syntax: {exc}") from exc
        settings = data.get("tool", {}).get("otter", {})
        if key in settings:
            return settings[key], pyproject
    return None


def _from_pyproject(start: Path) -> ResolvedRoot | None:
    found = find_otter_setting("root", start)
    if found is None:
        return None
    root, pyproject = found
    if not isinstance(root, str) or not root:
        raise ConfigError(f"{pyproject}: [tool.otter] root must be a non-empty string")
    return ResolvedRoot(path=(pyproject.parent / Path(root).expanduser()).resolve(), source=str(pyproject))


def resolve_root(cwd: Path | None = None, environ: Mapping[str, str] | None = None) -> ResolvedRoot:
    """Work out the local root directory without touching the filesystem beyond reading config."""
    cwd = (cwd or Path.cwd()).resolve()
    environ = os.environ if environ is None else environ
    if value := environ.get(ROOT_ENV_VAR):
        return ResolvedRoot(path=(cwd / Path(value).expanduser()).resolve(), source=ROOT_ENV_VAR)
    if found := _from_pyproject(cwd):
        return found
    raise RootNotConfiguredError(
        f"no local root directory configured: set {ROOT_ENV_VAR}, or run inside a project whose "
        f'pyproject.toml has [tool.otter] root = "<dir>"'
    )


def root_dir() -> Path:
    """The local root directory, created if it does not exist yet."""
    path = resolve_root().path
    path.mkdir(parents=True, exist_ok=True)
    return path

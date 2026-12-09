"""Load `<local root>/.env`: the one file that holds secret values.

Configs reference secrets by name (see otter_core.config.EnvSecret); the values live here.
Agents must never read this file.
"""

from pathlib import Path

from dotenv import load_dotenv

from otter_core.errors import RootNotConfiguredError
from otter_core.paths import resolve_root

__all__ = ["ENV_FILE_NAME", "load_local_env"]

ENV_FILE_NAME = ".env"


def load_local_env() -> Path | None:
    """Load `<local root>/.env` into os.environ, leaving variables that are already set alone.

    Returns the file loaded, or None if there is no local root or no .env file in it.
    """
    try:
        root = resolve_root().path
    except RootNotConfiguredError:
        return None
    path = root / ENV_FILE_NAME
    if not path.is_file():
        return None
    load_dotenv(path, override=False)
    return path

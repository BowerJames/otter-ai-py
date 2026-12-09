"""Thin CLI adapter: take a config path, load and validate it, call the service, print the result.

The gateway mounts `app` as `otter example` through the `otter.cli` entry point.
"""

from pathlib import Path

import cyclopts

from otter_core.config import load_config
from otter_example import service
from otter_example.config import GreetConfig

app = cyclopts.App(name="example", help="Reference package showing the otter package pattern.")


@app.command
async def greet(config: Path) -> None:
    """Greet someone as described by a config file.

    Parameters
    ----------
    config
        Path to a GreetConfig file (.yaml, .yml, .toml or .json).
    """
    for line in await service.greet(load_config(config, GreetConfig)):
        print(line)

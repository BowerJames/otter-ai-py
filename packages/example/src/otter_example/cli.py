"""Thin CLI adapter: resolve the config, load and validate it, call the service, print the result.

The gateway mounts `app` as `otter example` through the `otter.cli` entry point. A config
name given to `otter example <command> <name>` is looked up in `local/commands/example/<command>/`.
"""

import cyclopts

from otter_core.config import command_config_path, load_config
from otter_example import service
from otter_example.config import GreetConfig

PACKAGE = "example"

app = cyclopts.App(name=PACKAGE, help="Reference package showing the otter package pattern.")


@app.command
async def greet(config: str) -> None:
    """Greet someone as described by a GreetConfig.

    Parameters
    ----------
    config
        Config name, looked up in local/commands/example/greet/, or a path to a config file.
    """
    loaded = load_config(command_config_path(config, package=PACKAGE, command="greet"), GreetConfig)
    for line in await service.greet(loaded):
        print(line)

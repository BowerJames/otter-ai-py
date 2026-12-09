"""Entry point groups through which packages plug into the workspace.

A package declares these in its pyproject.toml:

    [project.entry-points."otter.cli"]
    <name> = "otter_<name>.cli:app"      # a cyclopts.App, mounted as `otter <name>`

    [project.entry-points."otter.configs"]
    <name> = "otter_<name>.config"       # a module whose __all__ lists its config models
"""

CLI_GROUP = "otter.cli"
CONFIG_GROUP = "otter.configs"

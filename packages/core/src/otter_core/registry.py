"""Entry point groups through which packages plug into the workspace.

A package declares these in its pyproject.toml:

    [project.entry-points."otter.factories"]
    <name> = "otter_<name>.service"          # the module whose @factory functions build components

    [project.entry-points."otter.schemas"]
    <name> = "otter_<name>.config"           # the config models
    <name>.events = "otter_<name>.events"    # optional: output models, if the package has them

    [project.entry-points."otter.cli"]
    <name> = "otter_<name>.cli:app"          # optional: utility commands, `otter <name> ...`

Every pydantic model in an `otter.schemas` module's `__all__`, and every factory, gets a JSON
Schema snapshot.
"""

CLI_GROUP = "otter.cli"
SCHEMA_GROUP = "otter.schemas"
FACTORIES_GROUP = "otter.factories"

"""Entry point groups through which packages plug into the workspace.

A package declares these in its pyproject.toml:

    [project.entry-points."otter.cli"]
    <name> = "otter_<name>.cli:app"            # a cyclopts.App, mounted as `otter <name>`

    [project.entry-points."otter.schemas"]
    <name> = "otter_<name>.config"             # required: the config models
    <name>.events = "otter_<name>.events"      # optional: output models, if the package has them

Every pydantic model in an `otter.schemas` module's `__all__` gets a JSON Schema snapshot.
"""

CLI_GROUP = "otter.cli"
SCHEMA_GROUP = "otter.schemas"

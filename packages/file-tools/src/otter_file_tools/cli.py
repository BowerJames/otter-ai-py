"""Thin CLI adapter: try a file tool directly, without a model.

The gateway mounts `app` as `otter file-tools`. `otter file-tools call <name>` runs
local/commands/file-tools/call/<name>.yaml: it builds the toolset its `toolset` names (a component
in local/components/file-tools/toolset/, or written inline), calls one tool with the given
arguments, prints what a model would see, and records the run with the toolset's settings in
place of its name.
"""

import sys
from typing import Annotated

import cyclopts

from otter_core.components import Component
from otter_core.config import command_config_path, load_config, resolve_component
from otter_core.runs.recorder import open_run, runs_dir
from otter_file_tools import service
from otter_file_tools.config import CallConfig, FileToolset
from otter_tools import service as tools
from otter_tools.render import render_call

PACKAGE = "file-tools"

TOOLSET_COMPONENT = Component(FileToolset, service.build_toolset)
"""The toolset components this package builds (`file-tools:<name>` from other packages' configs)."""

app = cyclopts.App(
    name=PACKAGE, help="Read-only file tools for agents, confined to a root folder: read, list and search files."
)


@app.command
async def call(config: str, *, as_json: Annotated[bool, cyclopts.Parameter(name="--json")] = False) -> None:
    """Call one file tool directly, as a model would, and print its output.

    Parameters
    ----------
    config
        Config name, looked up in local/commands/file-tools/call/, or a path to a config file.
    as_json
        Print the whole result (output, is_error, details, duration) as one line of JSON.
    """
    loaded = load_config(command_config_path(config, package=PACKAGE, command="call"), CallConfig)
    toolset = resolve_component(loaded.toolset, FileToolset, package=PACKAGE, kind="toolset")
    loaded = loaded.model_copy(update={"toolset": toolset})
    built = service.build_toolset(toolset)
    with open_run(
        runs_dir(), package=PACKAGE, command="call", ref=config, config=loaded, argv=sys.argv, announce=sys.stderr
    ) as run:
        result = await tools.call(built, loaded.tool, loaded.arguments)
        run.record(result)
        render_call(result, as_json=as_json)

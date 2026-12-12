"""Thin CLI adapter: build the model and tools a RunConfig names, run the loop, print, record.

The gateway mounts `app` as `otter agent-loop`. `otter agent-loop run <name>` runs
local/commands/agent-loop/run/<name>.yaml. Its model and toolsets are components owned by other
packages (`model-catalog:glm-chat`, `file-tools:repo`, or written inline), each built by its
package through otter_core.components. The run record keeps every component written inline in
place of its name, so it replays on its own; its last events are the transcript and the summary.
"""

import sys
from contextlib import aclosing
from typing import Annotated, cast

import cyclopts

from otter_agent_loop import service
from otter_agent_loop.config import RunConfig
from otter_agent_loop.interfaces import Model, Tool
from otter_agent_loop.render import renderer_for
from otter_core.components import ResolvedComponent, resolve
from otter_core.config import command_config_path, load_config
from otter_core.runs.recorder import open_run, runs_dir

PACKAGE = "agent-loop"

app = cyclopts.App(
    name=PACKAGE, help="Run a model in a loop: stream a turn, run its tool calls, send the results back, until it answers."
)


@app.command
async def run(config: str, *, as_json: Annotated[bool, cyclopts.Parameter(name="--json")] = False) -> None:
    """Run a model with tools until it answers, as described by a RunConfig.

    Parameters
    ----------
    config
        Config name, looked up in local/commands/agent-loop/run/, or a path to a config file.
    as_json
        Print every event as one line of JSON on stdout, for scripts and agents.
    """
    loaded = load_config(command_config_path(config, package=PACKAGE, command="run"), RunConfig)
    model_component = resolve(loaded.model, kind="model")
    toolsets = [resolve(ref, kind="toolset") for ref in loaded.tools]
    model = _model(model_component)
    tools = [tool for toolset in toolsets for tool in _tools(toolset)]
    loaded = loaded.model_copy(
        update={"model": model_component.inline(), "tools": [toolset.inline() for toolset in toolsets]}
    )
    renderer = renderer_for(as_json=as_json)
    with open_run(
        runs_dir(), package=PACKAGE, command="run", ref=config, config=loaded, argv=sys.argv, announce=sys.stderr
    ) as recording:
        call = service.run(
            model, tools, system_message=loaded.system_message, messages=loaded.messages, limits=loaded.limits
        )
        async with aclosing(call) as events:
            async for event in events:
                recording.record(event)
                renderer.render(event)


def _model(component: ResolvedComponent) -> Model:
    """What a model component built, checked to be something that streams turns."""
    if not callable(getattr(component.built, "stream", None)):
        raise TypeError(f"{component.package} built a {type(component.built).__name__}, which has no stream()")
    return cast(Model, component.built)


def _tools(component: ResolvedComponent) -> list[Tool]:
    """What a toolset component built, checked to be a list of tools."""
    built = component.built
    if not isinstance(built, list) or not all(callable(each) and hasattr(each, "definition") for each in built):
        raise TypeError(f"{component.package} built a {type(built).__name__}, not a list of tools")
    return cast(list[Tool], built)

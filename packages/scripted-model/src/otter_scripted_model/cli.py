"""Thin CLI adapter: try a scripted stream by playing it, and offer it as a model component.

The gateway mounts `app` as `otter scripted-model`. `otter scripted-model play <name>` runs
local/commands/scripted-model/play/<name>.yaml: it loads the scripted stream its `model` names
(local/components/scripted-model/model/, or written inline) and the fixed streams that names
(.../fixed-stream/), calls it once per fixed stream (or `calls` times), prints each call, and
records the run with every fixed stream's events in place of its name.

Other packages name a scripted stream as `scripted-model:<name>`: MODEL_COMPONENT builds it.
"""

import sys
from contextlib import aclosing
from typing import Annotated

import cyclopts

from otter_core.components import Component
from otter_core.config import command_config_path, load_config, resolve_component
from otter_core.runs.recorder import open_run, runs_dir
from otter_scripted_model import service
from otter_scripted_model.config import FixedStreamConfig, PlayConfig, ScriptedStreamConfig
from otter_scripted_model.events import CallStart
from otter_scripted_model.render import renderer_for

PACKAGE = "scripted-model"

app = cyclopts.App(
    name=PACKAGE,
    help="Scripted models: fixed streams of model-stream events, played back in a scripted order.",
)


def _resolve(config: ScriptedStreamConfig) -> ScriptedStreamConfig:
    """The scripted stream with each fixed stream's settings in place of its name."""
    streams = [resolve_component(stream, FixedStreamConfig, package=PACKAGE, kind="fixed-stream") for stream in config.streams]
    return config.model_copy(update={"streams": streams})


MODEL_COMPONENT = Component(ScriptedStreamConfig, service.build_scripted_stream, _resolve)
"""The model components this package builds (`scripted-model:<name>` from other packages'
configs): a scripted stream, which streams its next fixed stream when called."""


@app.command
async def play(config: str, *, as_json: Annotated[bool, cyclopts.Parameter(name="--json")] = False) -> None:
    """Call a scripted stream once per fixed stream (or `calls` times) and print each call.

    Parameters
    ----------
    config
        Config name, looked up in local/commands/scripted-model/play/, or a path to a config file.
    as_json
        Print every event as one line of JSON on stdout, for scripts and agents.
    """
    loaded = load_config(command_config_path(config, package=PACKAGE, command="play"), PlayConfig)
    script = _resolve(resolve_component(loaded.model, ScriptedStreamConfig, package=PACKAGE, kind="model"))
    loaded = loaded.model_copy(update={"model": script})
    model = service.build_scripted_stream(script)
    calls = loaded.calls or len(script.streams)
    renderer = renderer_for(as_json=as_json)
    with open_run(
        runs_dir(), package=PACKAGE, command="play", ref=config, config=loaded, argv=sys.argv, announce=sys.stderr
    ) as run:
        for call in range(1, calls + 1):
            start = CallStart(call=call)
            run.record(start)
            renderer.render(start)
            async with aclosing(model(system_message=None, messages=[], tools=[])) as events:
                async for event in events:
                    run.record(event)
                    renderer.render(event)
        renderer.close()

"""Thin CLI adapter: resolve the config, load it, check it against its protocol, stream, print.

The gateway mounts `app` as `otter model-stream`. A config name given to
`otter model-stream stream <name>` is looked up in `local/commands/model-stream/stream/`; its
`model` names a component in `local/components/model-stream/model/` (or is written inline).
The run record keeps the config with the model's settings in place of its name.

Output is printed by otter_model_stream.render (text, or JSON lines with --json). When
recording is on, each run's config and neutral events go to local/runs/model-stream/stream/.
"""

import sys
from contextlib import aclosing
from typing import Annotated

import cyclopts

from otter_core.components import Component
from otter_core.config import command_config_path, load_config, resolve_component
from otter_core.runs.recorder import open_run, runs_dir
from otter_model_stream import service
from otter_model_stream.config import ModelConfig, StreamConfig
from otter_model_stream.render import renderer_for

PACKAGE = "model-stream"

MODEL_COMPONENT = Component(ModelConfig, lambda config: service.build_model(config).stream)
"""The model components this package builds (`model-stream:<name>` from other packages' configs):
a built model's `stream`, which streams a turn when called."""

app = cyclopts.App(
    name=PACKAGE,
    help="Stream one model turn through any supported protocol, with the conversation in one neutral shape.",
)


@app.command
async def stream(config: str, *, as_json: Annotated[bool, cyclopts.Parameter(name="--json")] = False) -> None:
    """Stream one turn described by a StreamConfig.

    Parameters
    ----------
    config
        Config name, looked up in local/commands/model-stream/stream/, or a path to a config file.
    as_json
        Print every event as one line of JSON on stdout, for scripts and agents.
    """
    loaded = load_config(command_config_path(config, package=PACKAGE, command="stream"), StreamConfig)
    model = resolve_component(loaded.model, ModelConfig, package=PACKAGE, kind="model")
    loaded = loaded.model_copy(update={"model": model})
    service.prepare(loaded)  # report protocol-level mistakes before a run is opened
    renderer = renderer_for(as_json=as_json)
    with open_run(
        runs_dir(), package=PACKAGE, command="stream", ref=config, config=loaded, argv=sys.argv, announce=sys.stderr
    ) as run:
        async with aclosing(service.stream(loaded)) as events:
            async for event in events:
                run.record(event)
                renderer.render(event)

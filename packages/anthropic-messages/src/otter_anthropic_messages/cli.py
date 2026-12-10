"""Thin CLI adapter: resolve the config, load it, stream events from the service, print them.

The gateway mounts `app` as `otter anthropic-messages`. A config name given to
`otter anthropic-messages stream <name>` is looked up in `local/anthropic-messages/stream/`.

Output is printed by otter_anthropic_messages.render (text, or JSON lines with --json).

When recording is on (in this repo, by default; see otter_core.runs.recorder), each run's
config and events are also written to local/runs/anthropic-messages/stream/<run id>/, and
`[run: <path>]` and `[run <status>: <path>]` are printed to stderr as the run starts and ends.
"""

import sys
from contextlib import aclosing
from typing import Annotated

import cyclopts

from otter_anthropic_messages import service
from otter_anthropic_messages.config import StreamConfig
from otter_anthropic_messages.render import renderer_for
from otter_core.config import command_config_path, load_config
from otter_core.runs.recorder import open_run, runs_dir

PACKAGE = "anthropic-messages"

app = cyclopts.App(name=PACKAGE, help="Stream messages from any Anthropic Messages-compatible API.")


@app.command
async def stream(config: str, *, as_json: Annotated[bool, cyclopts.Parameter(name="--json")] = False) -> None:
    """Stream one Messages API turn described by a StreamConfig.

    Parameters
    ----------
    config
        Config name, looked up in local/anthropic-messages/stream/, or a path to a config file.
    as_json
        Print every event as one line of JSON on stdout, for scripts and agents.
    """
    loaded = load_config(command_config_path(config, package=PACKAGE, command="stream"), StreamConfig)
    renderer = renderer_for(as_json=as_json)
    with open_run(
        runs_dir(), package=PACKAGE, command="stream", ref=config, config=loaded, argv=sys.argv, announce=sys.stderr
    ) as run:
        async with aclosing(service.stream(loaded)) as events:
            async for event in events:
                run.record(event)
                renderer.render(event)

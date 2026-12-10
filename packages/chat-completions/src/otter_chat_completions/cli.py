"""Thin CLI adapter: resolve the config, load it, stream events from the service, print them.

The gateway mounts `app` as `otter chat-completions`. A config name given to
`otter chat-completions stream <name>` is looked up in `local/chat-completions/stream/`.

Output is printed by otter_chat_completions.render (text, or JSON lines with --json).

When recording is on (in this repo, by default; see otter_core.runs.recorder), each run's
config and events are also written to local/runs/chat-completions/stream/<run id>/, and
`[run: <path>]` and `[run <status>: <path>]` are printed to stderr as the run starts and ends.
"""

import sys
from contextlib import aclosing
from typing import Annotated

import cyclopts

from otter_chat_completions import service
from otter_chat_completions.config import StreamConfig
from otter_chat_completions.render import renderer_for
from otter_core.config import command_config_path, load_config
from otter_core.runs.recorder import open_run, runs_dir

PACKAGE = "chat-completions"

app = cyclopts.App(name=PACKAGE, help="Stream chat completions from any OpenAI-compatible API.")


@app.command
async def stream(config: str, *, as_json: Annotated[bool, cyclopts.Parameter(name="--json")] = False) -> None:
    """Stream a chat completion described by a StreamConfig.

    Parameters
    ----------
    config
        Config name, looked up in local/chat-completions/stream/, or a path to a config file.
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

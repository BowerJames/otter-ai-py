"""Thin CLI adapter: resolve the config, load it, stream events from the service, print them.

The gateway mounts `app` as `otter chat-completions`. A config name given to
`otter chat-completions stream <name>` is looked up in `local/chat-completions/stream/`.

Output: the answer text goes to stdout as it arrives, and each complete tool call as one
line, `→ name {arguments} (id)`; reasoning and the closing summary go to stderr, so stdout
holds only what the turn produced. With --json, every event, tool-call fragments included,
is printed to stdout as one line of JSON instead; the `message` event near the end holds the
whole turn in config shape, ready to append to the next config's messages.

When recording is on (in this repo, by default; see otter_core.runs.recorder), each run's
config and events are also written to local/runs/chat-completions/stream/<run id>/, and
`[run: <path>]` and `[run <status>: <path>]` are printed to stderr as the run starts and ends.
"""

import sys
from contextlib import aclosing
from typing import Annotated, TextIO

import cyclopts

from otter_chat_completions import service
from otter_chat_completions.config import StreamConfig
from otter_chat_completions.events import Finish, ReasoningDelta, StreamEvent, TextDelta, ToolCall
from otter_core.config import config_path, load_config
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
    loaded = load_config(config_path(config, package=PACKAGE, command="stream"), StreamConfig)
    renderer = _JsonRenderer() if as_json else _TextRenderer(sys.stdout, sys.stderr)
    with open_run(
        runs_dir(), package=PACKAGE, command="stream", ref=config, config=loaded, argv=sys.argv, announce=sys.stderr
    ) as run:
        async with aclosing(service.stream(loaded)) as events:
            async for event in events:
                run.record(event)
                renderer.render(event)


class _JsonRenderer:
    def render(self, event: StreamEvent) -> None:
        print(event.model_dump_json(), flush=True)


class _TextRenderer:
    def __init__(self, out: TextIO, err: TextIO) -> None:
        self._out = out
        self._err = err
        self._reasoning_open = False
        self._line_open = False

    def render(self, event: StreamEvent) -> None:
        match event:
            case ReasoningDelta(text=text):
                if not self._reasoning_open:
                    self._err.write("[reasoning]\n")
                    self._reasoning_open = True
                self._err.write(text)
                self._err.flush()
            case TextDelta(text=text):
                self._close_reasoning()
                self._out.write(text)
                self._out.flush()
                self._line_open = not text.endswith("\n")
            case ToolCall(id=call_id, name=name, arguments=arguments):
                self._close_reasoning()
                self._end_line()
                self._out.write(f"→ {name} {arguments} ({call_id})\n")
                self._out.flush()
            case Finish(reason=reason, usage=usage):
                self._close_reasoning()
                self._end_line()
                summary = f"finish: {reason or 'unknown'}"
                if usage is not None:
                    summary += f" · tokens: {usage.prompt_tokens} in, {usage.completion_tokens} out"
                    if usage.reasoning_tokens:
                        summary += f" ({usage.reasoning_tokens} reasoning)"
                self._err.write(f"[{summary}]\n")
                self._err.flush()

    def _end_line(self) -> None:
        if self._line_open:
            self._out.write("\n")
            self._out.flush()
            self._line_open = False

    def _close_reasoning(self) -> None:
        if self._reasoning_open:
            self._err.write("\n[/reasoning]\n")
            self._reasoning_open = False

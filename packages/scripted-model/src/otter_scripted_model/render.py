"""Print `play`'s events for people (text) or programs (JSON lines).

Text: each call's events as `otter model-stream stream` prints them (text and tool calls on
stdout; reasoning and the finish summary on stderr), under a `[call n]` marker on stderr.
JSON: every event, one per line, on stdout.
"""

import sys
from typing import Protocol, TextIO

from otter_model_stream.render import TextRenderer as StreamTextRenderer
from otter_scripted_model.events import CallStart, PlayEvent

__all__ = ["JsonRenderer", "Renderer", "TextRenderer", "renderer_for"]


class Renderer(Protocol):
    def render(self, event: PlayEvent) -> None: ...

    def close(self) -> None:
        """After the last event: end anything a call left open."""


def renderer_for(*, as_json: bool) -> Renderer:
    """The renderer for the --json flag, writing to the current stdout/stderr."""
    return JsonRenderer(sys.stdout) if as_json else TextRenderer(sys.stdout, sys.stderr)


class JsonRenderer:
    def __init__(self, out: TextIO) -> None:
        self._out = out

    def render(self, event: PlayEvent) -> None:
        print(event.model_dump_json(), file=self._out, flush=True)

    def close(self) -> None:
        pass


class TextRenderer:
    def __init__(self, out: TextIO, err: TextIO) -> None:
        self._out = out
        self._err = err
        self._stream: StreamTextRenderer | None = None

    def render(self, event: PlayEvent) -> None:
        if isinstance(event, CallStart):
            self._end_call()
            self._err.write(f"[call {event.call}]\n")
            self._err.flush()
            self._stream = StreamTextRenderer(self._out, self._err)  # fresh line state per call
        else:
            if self._stream is None:
                self._stream = StreamTextRenderer(self._out, self._err)
            self._stream.render(event)

    def close(self) -> None:
        self._end_call()

    def _end_call(self) -> None:
        """A fixed stream may end without a finish (one deliberately cut short): close its line."""
        if self._stream is not None:
            self._stream.close()

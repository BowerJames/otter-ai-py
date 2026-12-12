"""Print a run's events for people (text) or programs (JSON lines).

Text: the model's text and tool calls on stdout, as `otter model-stream stream` prints them;
reasoning, turn markers, tool results and the closing summary on stderr, so stdout holds what
the model said and did. JSON: every event, one per line, on stdout.
"""

import sys
from typing import Protocol, TextIO

from otter_agent_loop.events import Done, LoopEvent, ToolResult, Transcript, TurnStart
from otter_model_stream.render import TextRenderer as StreamTextRenderer
from otter_model_stream.render import usage_summary

__all__ = ["JsonRenderer", "Renderer", "TextRenderer", "renderer_for"]


class Renderer(Protocol):
    def render(self, event: LoopEvent) -> None: ...


def renderer_for(*, as_json: bool) -> Renderer:
    """The renderer for a run command's --json flag, writing to the current stdout/stderr."""
    return JsonRenderer(sys.stdout) if as_json else TextRenderer(sys.stdout, sys.stderr)


class JsonRenderer:
    def __init__(self, out: TextIO) -> None:
        self._out = out

    def render(self, event: LoopEvent) -> None:
        print(event.model_dump_json(), file=self._out, flush=True)


class TextRenderer:
    def __init__(self, out: TextIO, err: TextIO) -> None:
        self._err = err
        self._stream = StreamTextRenderer(out, err)

    def render(self, event: LoopEvent) -> None:
        match event:
            case TurnStart(turn=turn):
                self._note(f"[turn {turn}]")
            case ToolResult(id=call_id, name=name, is_error=is_error, duration=duration):
                self._note(f"[← {name} ({call_id}): {'error' if is_error else 'ok'} · {duration:.3f}s]")
            case Transcript():
                pass  # recorded, and printed with --json; too long to repeat as text
            case Done(reason=reason, turns=turns, usage=usage):
                summary = f"done: {reason} · {turns} turn{'s' if turns != 1 else ''}"
                if usage is not None:
                    summary += f" · tokens: {usage_summary(usage)}"
                self._note(f"[{summary}]")
            case _:
                self._stream.render(event)

    def _note(self, line: str) -> None:
        self._err.write(line + "\n")
        self._err.flush()

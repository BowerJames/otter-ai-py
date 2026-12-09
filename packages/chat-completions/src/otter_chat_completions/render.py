"""Print stream events for people (text) or programs (JSON lines). Used by this package's CLI and
by other packages' CLIs that stream chat completions, so every stream command prints the same way.

Text: the answer goes to stdout as it arrives, and each complete tool call as one line,
`→ name {arguments} (id)`; reasoning and the closing summary go to stderr, so stdout holds only
what the turn produced. JSON: every event, tool-call fragments included, as one line of JSON on
stdout; the `message` event near the end holds the whole turn in config shape.
"""

import sys
from typing import Protocol, TextIO

from otter_chat_completions.events import Finish, ReasoningDelta, StreamEvent, TextDelta, ToolCall

__all__ = ["JsonRenderer", "Renderer", "TextRenderer", "renderer_for"]


class Renderer(Protocol):
    def render(self, event: StreamEvent) -> None: ...


def renderer_for(*, as_json: bool) -> Renderer:
    """The renderer for a stream command's --json flag, writing to the current stdout/stderr."""
    return JsonRenderer() if as_json else TextRenderer(sys.stdout, sys.stderr)


class JsonRenderer:
    def render(self, event: StreamEvent) -> None:
        print(event.model_dump_json(), flush=True)


class TextRenderer:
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

"""Print stream events for people (text) or programs (JSON lines).

Text: the answer goes to stdout as it arrives, and each complete tool call as one line,
`→ name {input} (id)`; thinking and the closing summary go to stderr, so stdout holds only what
the turn produced. The summary shows cache use: `[finish: end_turn · tokens: 26 in, 4416 cached,
5 out]`. JSON: every event as one line of JSON on stdout; the `message` event near the end holds
the whole turn in config shape.
"""

import json
import sys
from typing import Protocol, TextIO

from otter_anthropic_messages.events import Finish, StreamEvent, TextDelta, ThinkingDelta, ToolUse, Usage

__all__ = ["JsonRenderer", "Renderer", "TextRenderer", "renderer_for", "usage_summary"]


class Renderer(Protocol):
    def render(self, event: StreamEvent) -> None: ...


def renderer_for(*, as_json: bool) -> Renderer:
    """The renderer for a stream command's --json flag, writing to the current stdout/stderr."""
    return JsonRenderer() if as_json else TextRenderer(sys.stdout, sys.stderr)


def usage_summary(usage: Usage) -> str:
    """`26 in, 4416 cached, 120 cache write, 5 out`: cache parts only when non-zero."""
    parts = [f"{usage.input_tokens} in"]
    if usage.cache_read_input_tokens:
        parts.append(f"{usage.cache_read_input_tokens} cached")
    if usage.cache_creation_input_tokens:
        parts.append(f"{usage.cache_creation_input_tokens} cache write")
    parts.append(f"{usage.output_tokens} out")
    return ", ".join(parts)


class JsonRenderer:
    def render(self, event: StreamEvent) -> None:
        print(event.model_dump_json(), flush=True)


class TextRenderer:
    def __init__(self, out: TextIO, err: TextIO) -> None:
        self._out = out
        self._err = err
        self._thinking_open = False
        self._line_open = False

    def render(self, event: StreamEvent) -> None:
        match event:
            case ThinkingDelta(text=text):
                if not self._thinking_open:
                    self._err.write("[thinking]\n")
                    self._thinking_open = True
                self._err.write(text)
                self._err.flush()
            case TextDelta(text=text):
                self._close_thinking()
                self._out.write(text)
                self._out.flush()
                self._line_open = not text.endswith("\n")
            case ToolUse(id=call_id, name=name, input=arguments):
                self._close_thinking()
                self._end_line()
                self._out.write(f"→ {name} {json.dumps(arguments, ensure_ascii=False)} ({call_id})\n")
                self._out.flush()
            case Finish(reason=reason, usage=usage):
                self._close_thinking()
                self._end_line()
                summary = f"finish: {reason or 'unknown'}"
                if usage is not None:
                    summary += f" · tokens: {usage_summary(usage)}"
                self._err.write(f"[{summary}]\n")
                self._err.flush()

    def _end_line(self) -> None:
        if self._line_open:
            self._out.write("\n")
            self._out.flush()
            self._line_open = False

    def _close_thinking(self) -> None:
        if self._thinking_open:
            self._err.write("\n[/thinking]\n")
            self._thinking_open = False

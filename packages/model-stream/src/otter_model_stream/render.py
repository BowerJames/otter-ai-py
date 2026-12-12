"""Print neutral stream events for people (text) or programs (JSON lines), whatever the protocol.
Used by this package's CLI and by other packages' CLIs that stream through model-stream.

Text: the answer goes to stdout as it arrives, and each complete tool call as one line,
`→ name {arguments} (id)`; reasoning and the closing summary go to stderr, so stdout holds only
what the turn produced. The summary gives the neutral and the protocol's own finish reason and
the token counts: `[finish: stop (end_turn) · tokens: 4442 in (4416 cached), 5 out]`.
JSON: every event as one line of JSON on stdout.
"""

import json
import sys
from typing import Protocol, TextIO

from otter_model_stream.events import Finish, ReasoningDelta, StreamEvent, TextDelta, ToolCall, Usage

__all__ = ["JsonRenderer", "Renderer", "TextRenderer", "renderer_for", "usage_summary"]


class Renderer(Protocol):
    def render(self, event: StreamEvent) -> None: ...


def renderer_for(*, as_json: bool) -> Renderer:
    """The renderer for a stream command's --json flag, writing to the current stdout/stderr."""
    return JsonRenderer() if as_json else TextRenderer(sys.stdout, sys.stderr)


def usage_summary(usage: Usage) -> str:
    """`4442 in (4416 cached, 20 written), 5 out (3 reasoning)`; cache and reasoning parts only when non-zero."""
    cache = [
        f"{count} {label}"
        for count, label in ((usage.cache_read_tokens, "cached"), (usage.cache_write_tokens, "written"))
        if count
    ]
    summary = f"{usage.input_tokens} in" + (f" ({', '.join(cache)})" if cache else "")
    summary += f", {usage.output_tokens} out"
    return summary + (f" ({usage.reasoning_tokens} reasoning)" if usage.reasoning_tokens else "")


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
                shown = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
                self._out.write(f"→ {name} {shown} ({call_id})\n")
                self._out.flush()
            case Finish(reason=reason, provider_reason=provider_reason, usage=usage):
                self._close_reasoning()
                self._end_line()
                summary = f"finish: {reason}" + (f" ({provider_reason})" if provider_reason else "")
                if usage is not None:
                    summary += f" · tokens: {usage_summary(usage)}"
                self._err.write(f"[{summary}]\n")
                self._err.flush()

    def close(self) -> None:
        """End an open text line and an open reasoning block: for a stream that stopped without
        a finish, before something else is printed."""
        self._close_reasoning()
        self._end_line()

    def _end_line(self) -> None:
        if self._line_open:
            self._out.write("\n")
            self._out.flush()
            self._line_open = False

    def _close_reasoning(self) -> None:
        if self._reasoning_open:
            self._err.write("\n[/reasoning]\n")
            self._reasoning_open = False

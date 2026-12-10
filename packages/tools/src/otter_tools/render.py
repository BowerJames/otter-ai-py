"""Print a direct tool call's result: shared by every tool package's `call` command."""

import json
import sys
from typing import TextIO

from otter_tools.events import CallResult

__all__ = ["render_call"]


def render_call(result: CallResult, *, as_json: bool, out: TextIO | None = None, err: TextIO | None = None) -> None:
    """Text: the output (what a model would see) on stdout, then details and a summary line on
    stderr. JSON: the whole CallResult as one line on stdout."""
    out = out or sys.stdout
    err = err or sys.stderr
    if as_json:
        print(result.model_dump_json(), file=out, flush=True)
        return
    print(result.output, file=out, flush=True)
    if result.details is not None:
        print(f"[details: {json.dumps(result.details, ensure_ascii=False)}]", file=err)
    status = "error" if result.is_error else "ok"
    print(f"[{result.tool}: {status} · {result.duration:.3f}s]", file=err, flush=True)

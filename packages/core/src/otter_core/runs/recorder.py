"""Record runs to <root>/runs/<id>.jsonl during development, so they can be explored later.

Recording is on when, first match wins:

1. The OTTER_RECORD environment variable is 1/true/yes/on (0/false/no/off turns it off).
2. `record = true` in the `[tool.otter]` table of the nearest pyproject.toml at or above the
   working directory that sets it. This repo's pyproject.toml does, so runs here are recorded.

Otherwise it is off, no file is written, and no local root is needed for it. Each run is one
file, named by a UUID; see otter_core.runs.record for its lines. `<root>/runs/latest` is a
symlink to the newest run file, for people browsing by hand.
"""

import asyncio
import os
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Literal, TextIO

from pydantic import BaseModel

from otter_core.errors import ConfigError, OtterError
from otter_core.paths import find_otter_setting, root_dir
from otter_core.runs.record import RunEnded, RunStarted
from otter_core.runs.store import display_path, point_latest

__all__ = ["RECORD_ENV_VAR", "RUNS_DIR_NAME", "RUN_SUFFIX", "Run", "open_run", "recording_enabled", "runs_dir"]

RECORD_ENV_VAR = "OTTER_RECORD"
RUNS_DIR_NAME = "runs"
RUN_SUFFIX = ".jsonl"
_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


def recording_enabled(cwd: Path | None = None, environ: Mapping[str, str] | None = None) -> bool:
    """Whether runs should be recorded, from OTTER_RECORD or `[tool.otter] record`."""
    environ = os.environ if environ is None else environ
    if (value := environ.get(RECORD_ENV_VAR)) is not None and value.strip():
        flag = value.strip().lower()
        if flag in _TRUE:
            return True
        if flag in _FALSE:
            return False
        raise ConfigError(f"{RECORD_ENV_VAR} must be one of 1/true/yes/on or 0/false/no/off, got {value!r}")
    found = find_otter_setting("record", (cwd or Path.cwd()).resolve())
    if found is None:
        return False
    setting, pyproject = found
    if not isinstance(setting, bool):
        raise ConfigError(f"{pyproject}: [tool.otter] record must be true or false")
    return setting


def runs_dir() -> Path | None:
    """`<root>/runs` when recording is on, else None (and no root is needed)."""
    return root_dir() / RUNS_DIR_NAME if recording_enabled() else None


class Run:
    """An open run. Each line written goes to its file (when recording) and to `echo`."""

    def __init__(self, run_id: str, path: Path | None, echo: Callable[[BaseModel], None] | None) -> None:
        self.id = run_id
        self.path = path
        self._echo = echo
        self._file: IO[str] | None = path.open("x", encoding="utf-8") if path is not None else None

    def write(self, line: BaseModel) -> None:
        """Append one line and flush it, so a crash keeps everything so far."""
        if self._file is not None:
            self._file.write(line.model_dump_json() + "\n")
            self._file.flush()
        if self._echo is not None:
            self._echo(line)

    def _close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


@contextmanager
def open_run(
    runs: Path | None,
    *,
    argv: Sequence[str],
    announce: TextIO | None = None,
    echo: Callable[[BaseModel], None] | None = None,
) -> Iterator[Run]:
    """Start a run: a new file `<runs>/<uuid>.jsonl` (none if `runs` is None) opening with its
    `run` line. On exit the `end` line records the outcome: ok, error (with the message) or
    interrupted. With `announce`, `[run: <path>]` is printed to it as the run starts and
    `[run <status>: <path>]` as it ends, so the path is in the output whether it is read from
    the top or the bottom (agents often see only the end)."""
    run_id = str(uuid.uuid4())
    started = datetime.now(UTC)
    path: Path | None = None
    if runs is not None:
        runs.mkdir(parents=True, exist_ok=True)
        path = runs / f"{run_id}{RUN_SUFFIX}"
    run = Run(run_id, path, echo)
    status: Literal["ok", "error", "interrupted"] = "ok"
    error: str | None = None
    try:
        run.write(RunStarted(id=run_id, argv=list(argv), started_at=started))
        if path is not None and runs is not None:
            point_latest(runs, path)
            if announce is not None:
                print(f"[run: {display_path(path)}]", file=announce, flush=True)
        yield run
    except (KeyboardInterrupt, asyncio.CancelledError):
        status = "interrupted"
        raise
    except OtterError as exc:
        status, error = "error", str(exc)
        raise
    except BaseException as exc:
        status, error = "error", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        ended = datetime.now(UTC)
        duration = round((ended - started).total_seconds(), 3)
        run.write(RunEnded(status=status, ended_at=ended, duration_seconds=duration, error=error))
        run._close()
        if path is not None and announce is not None:
            print(f"[run {status}: {display_path(path)}]", file=announce, flush=True)

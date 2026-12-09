"""Record command runs to <root>/runs/ during development, so their output can be explored later.

Recording is on when, first match wins:

1. The OTTER_RECORD environment variable is 1/true/yes/on (0/false/no/off turns it off).
2. `record = true` in the `[tool.otter]` table of the nearest pyproject.toml at or above the
   working directory that sets it. This repo's pyproject.toml does, so runs here are recorded.

Otherwise it is off, nothing is written, and no local root is needed. Each run gets a folder:

    <root>/runs/<package>/<command>/<YYYYMMDD-HHMMSS>-<config name>-<8 random chars>/
        config.json     the loaded config; secrets appear as "**********"
        events.jsonl    one event per line, flushed as each is recorded
        run.json        a RunRecord: argv, timings, status and error
    <root>/runs/latest  symlink to the most recent run

Package CLIs use it like this; services never do:

    with open_run(runs_dir(), package=PACKAGE, command="stream", ref=config, config=loaded,
                  argv=sys.argv, announce=sys.stderr) as run:
        for event in events:
            run.record(event)
"""

import asyncio
import json
import os
import re
import secrets
import string
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Literal, TextIO

from pydantic import BaseModel

from otter_core.config import SUPPORTED_SUFFIXES
from otter_core.errors import ConfigError, OtterError
from otter_core.paths import find_otter_setting, root_dir
from otter_core.runs.record import RunRecord

__all__ = [
    "RECORD_ENV_VAR",
    "RUNS_DIR_NAME",
    "Run",
    "open_run",
    "recording_enabled",
    "runs_dir",
]

RECORD_ENV_VAR = "OTTER_RECORD"
RUNS_DIR_NAME = "runs"
LATEST_LINK_NAME = "latest"
SUFFIX_LENGTH = 8
_SUFFIX_ALPHABET = string.ascii_lowercase + string.digits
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
    """For cli.py: `<root>/runs` when recording is on, else None (and no root is needed)."""
    return root_dir() / RUNS_DIR_NAME if recording_enabled() else None


class Run:
    """An open run. When recording is off it has no path and records nothing."""

    def __init__(self, path: Path | None = None, record: RunRecord | None = None) -> None:
        self.path = path
        self._record = record
        self._events: IO[str] | None = None
        if path is not None:
            self._events = (path / "events.jsonl").open("a", encoding="utf-8")

    @property
    def id(self) -> str | None:
        return self._record.id if self._record is not None else None

    def record(self, event: BaseModel) -> None:
        """Append one event to events.jsonl and flush it, so a crash keeps everything so far."""
        if self._events is None or self._record is None:
            return
        self._events.write(event.model_dump_json() + "\n")
        self._events.flush()
        self._record = self._record.model_copy(update={"events": self._record.events + 1})

    def _finish(self, status: Literal["ok", "error", "interrupted"], error: str | None) -> None:
        if self._events is not None:
            self._events.close()
            self._events = None
        if self.path is None or self._record is None:
            return
        ended = datetime.now(UTC)
        self._record = self._record.model_copy(
            update={
                "ended_at": ended,
                "duration_seconds": round((ended - self._record.started_at).total_seconds(), 3),
                "status": status,
                "error": error,
            }
        )
        _write_record(self.path, self._record)


@contextmanager
def open_run(
    runs: Path | None,
    *,
    package: str,
    command: str,
    ref: str,
    config: BaseModel,
    argv: Sequence[str],
    announce: TextIO | None = None,
) -> Iterator[Run]:
    """Open a run folder under `runs` (from `runs_dir()`), or a no-op run if `runs` is None.

    `ref` is the config as given on the command line; its name (or file stem) goes in the id.
    On exit, run.json records the outcome: ok, error (with the message) or interrupted.
    When `announce` is given, `[run: <path>]` is printed to it as the run starts and
    `[run <status>: <path>]` as it ends, so the path is in the output whether it is read
    from the top or the bottom (agents often see only the end).
    """
    if runs is None:
        yield Run()
        return
    started = datetime.now(UTC)
    path = _create_run_dir(runs / package / command, started, _slug(ref))
    record = RunRecord(
        id=path.name,
        package=package,
        command=command,
        config=ref,
        argv=list(argv),
        started_at=started,
        status="running",
    )
    _write_json(path / "config.json", config.model_dump(mode="json"))
    _write_record(path, record)
    _point_latest(runs, path)
    if announce is not None:
        print(f"[run: {_display(path)}]", file=announce, flush=True)

    run = Run(path, record)
    status: Literal["ok", "error", "interrupted"] = "ok"
    error: str | None = None
    try:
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
        run._finish(status, error)
        if announce is not None:
            print(f"[run {status}: {_display(path)}]", file=announce, flush=True)


def _suffix() -> str:
    return "".join(secrets.choice(_SUFFIX_ALPHABET) for _ in range(SUFFIX_LENGTH))


def _slug(ref: str) -> str:
    """The config's name for the run id: a bare name as given, a path's file stem.

    Uses the same rule as `config_path` for telling a name from a path.
    """
    as_path = Path(ref)
    is_path = len(as_path.parts) > 1 or as_path.suffix.lower() in SUPPORTED_SUFFIXES
    name = as_path.stem if is_path else ref
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "run"


def _create_run_dir(parent: Path, started: datetime, slug: str, attempts: int = 5) -> Path:
    """Create a new, empty run folder. Creation fails if the folder exists, so runs never share one."""
    parent.mkdir(parents=True, exist_ok=True)
    for _ in range(attempts):
        path = parent / f"{started:%Y%m%d-%H%M%S}-{slug}-{_suffix()}"
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path
    raise RuntimeError(f"could not create a unique run folder in {parent} after {attempts} attempts")


def _point_latest(runs: Path, path: Path) -> None:
    """Point <runs>/latest at `path`, replacing the link atomically. Best effort: skipped if links fail."""
    link = runs / LATEST_LINK_NAME
    temporary = runs / f".{LATEST_LINK_NAME}-{_suffix()}"
    try:
        temporary.symlink_to(path.relative_to(runs), target_is_directory=True)
        os.replace(temporary, link)
    except OSError:
        temporary.unlink(missing_ok=True)


def _display(path: Path) -> Path:
    try:
        return path.relative_to(Path.cwd())
    except ValueError:
        return path


def _write_record(path: Path, record: RunRecord) -> None:
    _write_json(path / "run.json", record.model_dump(mode="json"))


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

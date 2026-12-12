"""Find, list and remove run files in <root>/runs (see recorder.py for how they are made).

Only files that are verifiably runs are ever touched: `<uuid>.jsonl`, whose first line is a
valid `run` line with that same id. Symlinks are never followed, and anything else in runs/
(older run folders included) is left alone.
"""

import os
import re
import secrets
import string
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, ValidationError

from otter_core.errors import UsageError
from otter_core.runs.record import ActionRecord, ComponentRecord, RunEnded, RunStarted

__all__ = [
    "LATEST_LINK_NAME",
    "RUN_FILE_PATTERN",
    "STILL_RUNNING_FOR",
    "StoredRun",
    "display_path",
    "find_runs",
    "parse_age",
    "point_latest",
    "remove_runs",
    "select_runs",
]

LATEST_LINK_NAME = "latest"
RUN_FILE_PATTERN = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.jsonl$")
STILL_RUNNING_FOR = timedelta(hours=1)
"""A run without an `end` line younger than this may belong to a live process, so it is never removed."""

_AGE_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days", "w": "weeks"}


@dataclass(frozen=True)
class StoredRun:
    path: Path
    started: RunStarted
    ended: RunEnded | None
    component: str | None
    """The factory of the component it built, if the file got that far."""
    actions: int
    lines: int

    @property
    def status(self) -> str:
        return self.ended.status if self.ended is not None else "running"

    def may_be_running(self, now: datetime) -> bool:
        return self.ended is None and now - self.started.started_at < STILL_RUNNING_FOR


def find_runs(
    runs: Path, *, status: Collection[str] | None = None, component: str | None = None
) -> list[StoredRun]:
    """Every verifiable run in `runs`, newest first, optionally narrowed by status and by the
    factory of its component."""
    found = [
        run
        for run in _scan(runs)
        if (not status or run.status in status) and (component is None or run.component == component)
    ]
    return sorted(found, key=lambda run: (run.started.started_at, run.started.id), reverse=True)


def select_runs(
    runs: list[StoredRun], *, now: datetime, older_than: timedelta | None = None, keep: int | None = None
) -> list[StoredRun]:
    """The runs (from `find_runs`, newest first) beyond the newest `keep` and older than
    `older_than`. Either limit may be None, meaning no limit."""
    selected: list[StoredRun] = []
    for rank, run in enumerate(runs):
        if keep is not None and rank < keep:
            continue
        if older_than is not None and now - run.started.started_at <= older_than:
            continue
        selected.append(run)
    return selected


def remove_runs(runs: Path, selected: list[StoredRun]) -> None:
    """Delete the selected run files and repair `latest`."""
    for run in selected:
        if run.path.is_symlink() or not run.path.is_file():
            continue
        run.path.unlink()
    _repair_latest(runs)


def point_latest(runs: Path, path: Path) -> None:
    """Point <runs>/latest at `path`, replacing the link atomically. Best effort: skipped if links fail."""
    link = runs / LATEST_LINK_NAME
    if link.exists() and not link.is_symlink():
        return  # a real file or folder someone put there: leave it alone
    temporary = runs / f".{LATEST_LINK_NAME}-{''.join(secrets.choice(string.ascii_lowercase) for _ in range(8))}"
    try:
        temporary.symlink_to(path.relative_to(runs))
        os.replace(temporary, link)
    except OSError:
        temporary.unlink(missing_ok=True)


def parse_age(text: str) -> timedelta:
    """`30m`, `12h`, `7d`, `2w` (also `s`) as a timedelta."""
    match = re.fullmatch(r"\s*(\d+)\s*([smhdw])\s*", text.lower())
    if match is None:
        raise UsageError(f"invalid age {text!r}: use a number and a unit, e.g. 30m, 12h, 7d or 2w")
    return timedelta(**{_AGE_UNITS[match.group(2)]: int(match.group(1))})


def display_path(path: Path) -> Path:
    """`path` relative to the working directory when it is inside it, else as given."""
    try:
        return path.relative_to(Path.cwd())
    except ValueError:
        return path


def _scan(runs: Path) -> Iterator[StoredRun]:
    if runs.is_symlink() or not runs.is_dir():
        return
    for path in runs.iterdir():
        if path.is_symlink() or not path.is_file() or not RUN_FILE_PATTERN.match(path.name):
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines:
            continue
        try:
            started = RunStarted.model_validate_json(lines[0])
        except ValidationError:
            continue
        if f"{started.id}.jsonl" != path.name:
            continue
        yield StoredRun(
            path=path,
            started=started,
            ended=_parse(RunEnded, lines[-1]) if len(lines) > 1 else None,
            component=component.component if len(lines) > 1 and (component := _parse(ComponentRecord, lines[1])) else None,
            actions=sum(1 for line in lines if _parse(ActionRecord, line) is not None),
            lines=len(lines),
        )


def _parse[LineT: BaseModel](model: type[LineT], line: str) -> LineT | None:
    if f'"kind":"{model.model_fields["kind"].default}"' not in line:
        return None
    try:
        return model.model_validate_json(line)
    except ValidationError:
        return None


def _repair_latest(runs: Path) -> None:
    """Keep `latest` if its run still exists; else point it at the newest run left, or remove it."""
    link = runs / LATEST_LINK_NAME
    if not link.is_symlink() or link.exists():
        return  # missing, a real file someone put there, or still valid
    remaining = find_runs(runs)
    if remaining:
        point_latest(runs, remaining[0].path)
    else:
        link.unlink()

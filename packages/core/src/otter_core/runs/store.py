"""Find, list and remove run records under <root>/runs (see recorder.py for how they are made).

Only folders that are verifiably runs are ever touched: `runs/<package>/<command>/<id>/` where
the id has the run id format and run.json is a valid RunRecord for that same id, package and
command. Symlinks are never followed, and anything else in runs/ is left alone.
"""

import os
import re
import secrets
import shutil
import string
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from pydantic import ValidationError

from otter_core.errors import UsageError
from otter_core.runs.record import RunRecord

__all__ = [
    "LATEST_LINK_NAME",
    "RUN_ID_PATTERN",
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
RUN_ID_PATTERN = re.compile(r"^\d{8}-\d{6}-[a-z0-9-]+-[a-z0-9]{8}$")
STILL_RUNNING_FOR = timedelta(hours=1)
"""A `running` record younger than this may belong to a live process, so it is never removed."""

_AGE_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days", "w": "weeks"}


@dataclass(frozen=True)
class StoredRun:
    path: Path
    record: RunRecord

    def may_be_running(self, now: datetime) -> bool:
        return self.record.status == "running" and now - self.record.started_at < STILL_RUNNING_FOR


def find_runs(
    runs: Path,
    *,
    package: str | None = None,
    command: str | None = None,
    status: Collection[str] | None = None,
) -> list[StoredRun]:
    """Every verifiable run under `runs`, newest first, optionally narrowed by package, command and status."""
    found = [
        run
        for run in _scan(runs)
        if (package is None or run.record.package == package)
        and (command is None or run.record.command == command)
        and (not status or run.record.status in status)
    ]
    return sorted(found, key=lambda run: (run.record.started_at, run.record.id), reverse=True)


def select_runs(
    runs: list[StoredRun], *, now: datetime, older_than: timedelta | None = None, keep: int | None = None
) -> list[StoredRun]:
    """The runs (from `find_runs`, newest first) that are older than `older_than` and beyond the
    newest `keep` of their package and command. Either limit may be None, meaning no limit."""
    selected: list[StoredRun] = []
    seen: dict[tuple[str, str], int] = {}
    for run in runs:
        group = (run.record.package, run.record.command)
        rank = seen.get(group, 0)
        seen[group] = rank + 1
        if keep is not None and rank < keep:
            continue
        if older_than is not None and now - run.record.started_at <= older_than:
            continue
        selected.append(run)
    return selected


def remove_runs(runs: Path, selected: list[StoredRun]) -> None:
    """Delete the selected run folders, tidy empty package/command folders, and repair `latest`."""
    for run in selected:
        if run.path.is_symlink() or not run.path.is_dir():
            continue
        shutil.rmtree(run.path)
    for command_dir in {run.path.parent for run in selected}:
        for directory in (command_dir, command_dir.parent):
            if directory.is_dir() and not directory.is_symlink() and not any(directory.iterdir()):
                directory.rmdir()
    _repair_latest(runs)


def point_latest(runs: Path, path: Path) -> None:
    """Point <runs>/latest at `path`, replacing the link atomically. Best effort: skipped if links fail."""
    link = runs / LATEST_LINK_NAME
    temporary = runs / f".{LATEST_LINK_NAME}-{''.join(secrets.choice(string.ascii_lowercase) for _ in range(8))}"
    try:
        temporary.symlink_to(path.relative_to(runs), target_is_directory=True)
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
    for package_dir in _real_dirs(runs):
        for command_dir in _real_dirs(package_dir):
            for run_dir in _real_dirs(command_dir):
                if not RUN_ID_PATTERN.match(run_dir.name):
                    continue
                record_file = run_dir / "run.json"
                if record_file.is_symlink() or not record_file.is_file():
                    continue
                try:
                    record = RunRecord.model_validate_json(record_file.read_bytes())
                except ValidationError:
                    continue
                if (record.id, record.package, record.command) == (run_dir.name, package_dir.name, command_dir.name):
                    yield StoredRun(path=run_dir, record=record)


def _real_dirs(directory: Path) -> list[Path]:
    if directory.is_symlink() or not directory.is_dir():
        return []
    return [path for path in directory.iterdir() if path.is_dir() and not path.is_symlink()]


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

"""`otter dev`: tools for working on the workspace itself."""

import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

import cyclopts

from otter_core.errors import UsageError
from otter_core.paths import resolve_root
from otter_core.runs.recorder import RUNS_DIR_NAME
from otter_core.runs.store import StoredRun, display_path, find_runs, parse_age, remove_runs, select_runs
from otter_core.schemas import stale_schemas, write_schemas

app = cyclopts.App(name="dev", help="Tools for working on the otter workspace.")
runs = cyclopts.App(
    name="runs",
    help="List and remove run records in <root>/runs.",
    default_parameter=cyclopts.Parameter(negative=()),  # no --no-all / --empty-status noise
)
app.command(runs)

Status = Literal["ok", "error", "interrupted", "running"]


@app.command
def root() -> None:
    """Print the local root directory (stdout) and where that setting came from (stderr)."""
    resolved = resolve_root()
    print(resolved.path)
    print(f"from: {resolved.source}", file=sys.stderr)


@app.command
def schemas(*, check: bool = False) -> int:
    """Regenerate the JSON Schema snapshots of every package's config models.

    Parameters
    ----------
    check
        Only report stale snapshots, exiting 1 if there are any, instead of writing them.
    """
    if check:
        stale = stale_schemas()
        for path in stale:
            print(f"stale: {path}", file=sys.stderr)
        return 1 if stale else 0
    for path in write_schemas():
        print(f"{'updated' if path.exists() else 'removed'}: {path}")
    return 0


@runs.command(name="list")
def list_runs(
    *,
    package: str | None = None,
    command: str | None = None,
    status: list[Status] | None = None,
    last: int | None = None,
) -> None:
    """List recorded runs, newest first: id, status, event count and path.

    Parameters
    ----------
    package
        Only runs of this package, e.g. chat-completions.
    command
        Only runs of this command, e.g. stream.
    status
        Only runs with this status; repeat to allow several.
    last
        Only the newest N runs.
    """
    found = find_runs(_runs_dir(), package=package, command=command, status=status)
    shown = found[:last] if last is not None else found
    for run in shown:
        print(_describe(run))
    _summary(f"{len(shown)} of {len(found)} runs" if last is not None else f"{len(found)} runs")


@runs.command
def clean(
    *,
    older_than: str | None = None,
    keep: int | None = None,
    package: str | None = None,
    command: str | None = None,
    status: list[Status] | None = None,
    all_runs: Annotated[bool, cyclopts.Parameter(name="--all")] = False,
    dry_run: bool = False,
    yes: Annotated[bool, cyclopts.Parameter(name=["--yes", "-y"])] = False,
) -> int:
    """Remove recorded runs. Choose what to remove with --older-than, --keep, --status or --all.

    Filters combine: `--package chat-completions --older-than 1d` removes that package's runs
    older than a day. A run still marked running that started under an hour ago is kept, in case
    its process is live. `latest` is repointed at the newest run left.

    The runs are listed first. At a terminal, removing them needs a `y` answer; elsewhere (agents,
    scripts) the command refuses unless -y is given, so it never waits for input.

    Parameters
    ----------
    older_than
        Only runs that started longer ago than this, e.g. 30m, 12h, 7d or 2w.
    keep
        Keep the newest N runs of each package and command; remove the rest.
    package
        Only runs of this package.
    command
        Only runs of this command.
    status
        Only runs with this status; repeat to allow several.
    all_runs
        Remove every run that the other filters allow. Needed when no other selection is given.
    dry_run
        Print what would be removed, and remove nothing.
    yes
        Remove without asking.
    """
    if older_than is None and keep is None and not status and not all_runs:
        raise UsageError("choose what to remove: --older-than, --keep, --status, or --all for every run")
    if keep is not None and keep < 0:
        raise UsageError("--keep must be 0 or more")
    age = parse_age(older_than) if older_than is not None else None
    now = datetime.now(UTC)
    root = _runs_dir()
    candidates = select_runs(
        find_runs(root, package=package, command=command, status=status), now=now, older_than=age, keep=keep
    )
    selected = [run for run in candidates if not run.may_be_running(now)]
    for run in candidates:
        if run.may_be_running(now):
            _summary(f"kept (may still be running): {display_path(run.path)}")
    if dry_run or (selected and not yes):
        for run in selected:
            print(f"would remove: {display_path(run.path)}")
    if dry_run:
        _summary(f"would remove {len(selected)} runs")
        return 0
    if selected and not yes:
        if not _interactive():
            sys.stdout.flush()  # the list first, then the gateway's error line
            raise UsageError(f"not removing {len(selected)} runs without confirmation; pass -y to confirm")
        if not _confirm(f"Remove {len(selected)} runs? [y/N] "):
            _summary("cancelled; nothing removed")
            return 1
    remove_runs(root, selected)
    for run in selected:
        print(f"removed: {display_path(run.path)}")
    _summary(f"removed {len(selected)} runs")
    return 0


def _runs_dir() -> Path:
    return resolve_root().path / RUNS_DIR_NAME


def _describe(run: StoredRun) -> str:
    record = run.record
    return f"{record.status:<11}  {record.events:>5} events  {display_path(run.path)}"


def _interactive() -> bool:
    """Whether someone can answer a question: stdin is a terminal."""
    return sys.stdin.isatty()


def _confirm(question: str) -> bool:
    sys.stdout.flush()
    print(question, end="", file=sys.stderr, flush=True)
    return sys.stdin.readline().strip().lower() in {"y", "yes"}


def _summary(line: str) -> None:
    """Notes and counts go to stderr, after everything already printed to stdout."""
    sys.stdout.flush()
    print(line, file=sys.stderr, flush=True)

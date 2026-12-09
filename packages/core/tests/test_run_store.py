from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from otter_core.errors import UsageError
from otter_core.runs.record import RunRecord
from otter_core.runs.store import (
    LATEST_LINK_NAME,
    StoredRun,
    find_runs,
    parse_age,
    point_latest,
    remove_runs,
    select_runs,
)

NOW = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)


def make_run(
    runs: Path,
    *,
    age: timedelta,
    package: str = "pkg",
    command: str = "cmd",
    status: str = "ok",
    suffix: str = "aaaaaaaa",
    name: str = "conf",
) -> Path:
    started = NOW - age
    run_id = f"{started:%Y%m%d-%H%M%S}-{name}-{suffix}"
    path = runs / package / command / run_id
    path.mkdir(parents=True)
    record = RunRecord.model_validate(
        {
            "id": run_id,
            "package": package,
            "command": command,
            "config": name,
            "argv": [],
            "started_at": started,
            "status": status,
        }
    )
    (path / "run.json").write_text(record.model_dump_json(), encoding="utf-8")
    (path / "events.jsonl").write_text("{}\n", encoding="utf-8")
    return path


def ids(runs: list[StoredRun]) -> list[str]:
    return [run.path.name.rsplit("-", 1)[-1] for run in runs]


# --- finding -------------------------------------------------------------------------------


def test_finds_runs_newest_first_and_filters(tmp_path: Path) -> None:
    make_run(tmp_path, age=timedelta(days=3), suffix="old00000")
    make_run(tmp_path, age=timedelta(days=1), suffix="new00000", status="error")
    make_run(tmp_path, age=timedelta(days=2), suffix="other000", package="other", command="go")

    assert ids(find_runs(tmp_path)) == ["new00000", "other000", "old00000"]
    assert ids(find_runs(tmp_path, package="pkg")) == ["new00000", "old00000"]
    assert ids(find_runs(tmp_path, command="go")) == ["other000"]
    assert ids(find_runs(tmp_path, status=["error"])) == ["new00000"]
    assert ids(find_runs(tmp_path, status=["ok", "error"], package="pkg")) == ["new00000", "old00000"]


def test_missing_runs_dir_has_no_runs(tmp_path: Path) -> None:
    assert find_runs(tmp_path / "absent") == []


def test_only_verifiable_runs_are_found(tmp_path: Path) -> None:
    real = make_run(tmp_path, age=timedelta(days=1))
    command_dir = real.parent
    (command_dir / "not-a-run-id").mkdir()  # wrong name format
    no_record = command_dir / "20261201-000000-conf-bbbbbbbb"
    no_record.mkdir()  # no run.json
    bad_record = command_dir / "20261201-000000-conf-cccccccc"
    bad_record.mkdir()
    (bad_record / "run.json").write_text("{not json", encoding="utf-8")
    moved = make_run(tmp_path, age=timedelta(days=2), suffix="dddddddd")
    moved.rename(command_dir / "20261201-000000-conf-eeeeeeee")  # record id no longer matches folder
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "mine.txt").write_text("keep", encoding="utf-8")

    assert [run.path for run in find_runs(tmp_path)] == [real]


def test_symlinked_folders_are_never_followed(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    target = make_run(outside, age=timedelta(days=1))
    runs = tmp_path / "runs"
    (runs / "pkg").mkdir(parents=True)
    (runs / "pkg" / "cmd").symlink_to(target.parent, target_is_directory=True)
    (runs / "linked").symlink_to(outside / "pkg", target_is_directory=True)

    assert find_runs(runs) == []


# --- selecting -----------------------------------------------------------------------------


def test_older_than_selects_by_start_time(tmp_path: Path) -> None:
    make_run(tmp_path, age=timedelta(days=8), suffix="eight000")
    make_run(tmp_path, age=timedelta(days=2), suffix="two00000")
    found = find_runs(tmp_path)
    assert ids(select_runs(found, now=NOW, older_than=timedelta(days=7))) == ["eight000"]
    assert ids(select_runs(found, now=NOW, older_than=timedelta(days=1))) == ["two00000", "eight000"]


def test_keep_counts_per_package_and_command(tmp_path: Path) -> None:
    for day in range(1, 4):
        make_run(tmp_path, age=timedelta(days=day), suffix=f"a{day}000000")
        make_run(tmp_path, age=timedelta(days=day), suffix=f"b{day}000000", command="other")
    found = find_runs(tmp_path)
    assert sorted(ids(select_runs(found, now=NOW, keep=2))) == ["a3000000", "b3000000"]
    assert len(select_runs(found, now=NOW, keep=0)) == 6


def test_keep_and_older_than_combine(tmp_path: Path) -> None:
    for day in (1, 5, 10):
        make_run(tmp_path, age=timedelta(days=day), suffix=f"d{day:02}00000")
    found = find_runs(tmp_path)
    # Keeping 1 leaves days 5 and 10 as candidates; only day 10 is also older than a week.
    assert ids(select_runs(found, now=NOW, keep=1, older_than=timedelta(days=7))) == ["d1000000"]


def test_no_limits_select_everything(tmp_path: Path) -> None:
    make_run(tmp_path, age=timedelta(days=1))
    assert len(select_runs(find_runs(tmp_path), now=NOW)) == 1


@pytest.mark.parametrize(("age", "expected"), [(timedelta(minutes=10), True), (timedelta(hours=2), False)])
def test_recent_running_runs_may_be_live(tmp_path: Path, age: timedelta, expected: bool) -> None:
    make_run(tmp_path, age=age, status="running")
    [run] = find_runs(tmp_path)
    assert run.may_be_running(NOW) is expected


def test_finished_runs_are_never_live(tmp_path: Path) -> None:
    make_run(tmp_path, age=timedelta(seconds=1), status="ok")
    [run] = find_runs(tmp_path)
    assert run.may_be_running(NOW) is False


# --- removing ------------------------------------------------------------------------------


def test_remove_deletes_runs_and_tidies_empty_folders(tmp_path: Path) -> None:
    gone = make_run(tmp_path, age=timedelta(days=2), package="solo", suffix="gone0000")
    stays = make_run(tmp_path, age=timedelta(days=1), suffix="stays000")
    remove_runs(tmp_path, [run for run in find_runs(tmp_path) if run.path == gone])

    assert not gone.exists()
    assert not (tmp_path / "solo").exists()
    assert stays.is_dir()


def test_latest_is_repointed_when_its_run_is_removed(tmp_path: Path) -> None:
    older = make_run(tmp_path, age=timedelta(days=2), suffix="older000")
    newest = make_run(tmp_path, age=timedelta(days=1), suffix="newest00")
    point_latest(tmp_path, newest)
    remove_runs(tmp_path, [run for run in find_runs(tmp_path) if run.path == newest])

    assert (tmp_path / LATEST_LINK_NAME).resolve() == older.resolve()


def test_valid_latest_is_left_alone(tmp_path: Path) -> None:
    older = make_run(tmp_path, age=timedelta(days=2), suffix="older000")
    newest = make_run(tmp_path, age=timedelta(days=1), suffix="newest00")
    point_latest(tmp_path, older)  # e.g. someone pointed it by hand
    remove_runs(tmp_path, [run for run in find_runs(tmp_path) if run.path == newest])

    assert (tmp_path / LATEST_LINK_NAME).resolve() == older.resolve()


def test_latest_is_removed_when_no_runs_are_left(tmp_path: Path) -> None:
    only = make_run(tmp_path, age=timedelta(days=1))
    point_latest(tmp_path, only)
    remove_runs(tmp_path, find_runs(tmp_path))

    assert not (tmp_path / LATEST_LINK_NAME).is_symlink()
    assert list(tmp_path.iterdir()) == []


# --- ages ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("30s", timedelta(seconds=30)),
        ("30m", timedelta(minutes=30)),
        ("12h", timedelta(hours=12)),
        ("7d", timedelta(days=7)),
        ("2W", timedelta(weeks=2)),
        (" 1 d ", timedelta(days=1)),
    ],
)
def test_parse_age(text: str, expected: timedelta) -> None:
    assert parse_age(text) == expected


@pytest.mark.parametrize("text", ["7", "d", "1.5d", "-1d", "3x", "1d2h"])
def test_invalid_age_is_a_usage_error(text: str) -> None:
    with pytest.raises(UsageError, match="invalid age"):
        parse_age(text)

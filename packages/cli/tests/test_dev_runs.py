import io
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from otter_cli import dev
from otter_cli.dev import app
from otter_core.errors import UsageError
from otter_core.paths import ROOT_ENV_VAR
from otter_core.runs.record import ComponentRecord, RunStarted
from otter_core.runs.recorder import open_run


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path / "root"))
    return (tmp_path / "root" / "runs").resolve()


def make_run(runs: Path, *, age: timedelta, status: str = "ok", component: str = "pkg:factory") -> Path:
    """A run file that started `age` ago and ended with `status` ("running": it has no end yet)."""
    with open_run(runs, argv=[]) as run:
        run.write(ComponentRecord(component=component, config={}))
    assert run.path is not None
    lines = run.path.read_text().splitlines()
    started = RunStarted.model_validate_json(lines[0]).model_copy(update={"started_at": datetime.now(UTC) - age})
    body = [started.model_dump_json(), *lines[1:-1]]
    if status != "running":
        body.append(lines[-1].replace('"status":"ok"', f'"status":"{status}"'))
    run.path.write_text("\n".join(body) + "\n")
    return run.path


async def run_dev(*args: str) -> None:
    await app.run_async(list(args), result_action="return_value")


async def test_list_shows_newest_first(runs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    old = make_run(runs, age=timedelta(days=2))
    new = make_run(runs, age=timedelta(hours=1), status="error", component="pkg:other")

    await run_dev("runs", "list")
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert lines[0].split()[2:] == ["error", "pkg:other", "0", "actions", "3", "lines", str(new)]
    assert lines[1].split()[2:] == ["ok", "pkg:factory", "0", "actions", "3", "lines", str(old)]
    assert captured.err == "2 runs\n"

    await run_dev("runs", "list", "--component", "pkg:other")
    assert capsys.readouterr().out.split()[-1] == str(new)

    await run_dev("runs", "list", "--last", "1", "--status", "ok")
    captured = capsys.readouterr()
    assert captured.out.split()[-1] == str(old)
    assert captured.err == "1 of 1 runs\n"


async def test_list_with_no_runs(runs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    await run_dev("runs", "list")
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "0 runs\n")
    assert not runs.exists()  # listing never creates anything


async def test_clean_needs_a_selection(runs: Path) -> None:
    make_run(runs, age=timedelta(days=30))
    with pytest.raises(UsageError, match="choose what to remove"):
        await run_dev("runs", "clean")
    with pytest.raises(UsageError, match="choose what to remove"):
        await run_dev("runs", "clean", "--component", "pkg:factory")  # narrows, but doesn't choose
    assert len(list(runs.glob("*.jsonl"))) == 1


async def test_clean_older_than(runs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    old = make_run(runs, age=timedelta(days=8))
    new = make_run(runs, age=timedelta(days=1))

    await run_dev("runs", "clean", "--older-than", "7d", "-y")

    captured = capsys.readouterr()
    assert captured.out == f"removed: {old}\n"
    assert captured.err == "removed 1 runs\n"
    assert not old.exists()
    assert new.exists()


async def test_dry_run_removes_nothing(runs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    old = make_run(runs, age=timedelta(days=8))

    await run_dev("runs", "clean", "--all", "--dry-run")

    captured = capsys.readouterr()
    assert captured.out == f"would remove: {old}\n"
    assert captured.err == "would remove 1 runs\n"
    assert old.exists()


async def test_clean_keeps_runs_that_may_be_live(runs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    live = make_run(runs, age=timedelta(minutes=5), status="running")
    dead = make_run(runs, age=timedelta(hours=3), status="running")

    await run_dev("runs", "clean", "--status", "running", "--yes")

    captured = capsys.readouterr()
    assert captured.out == f"removed: {dead}\n"
    assert captured.err == f"kept (may still be running): {live}\nremoved 1 runs\n"
    assert live.exists()
    assert not dead.exists()


async def test_clean_status_and_keep(runs: Path) -> None:
    errors = [make_run(runs, age=timedelta(days=day), status="error") for day in (1, 2, 3)]
    ok = make_run(runs, age=timedelta(days=9))

    await run_dev("runs", "clean", "--status", "error", "--keep", "1", "-y")

    assert [path.exists() for path in errors] == [True, False, False]
    assert ok.exists()


@pytest.mark.parametrize(("args", "message"), [(["--older-than", "soon"], "invalid age"), (["--keep", "-1"], "--keep")])
async def test_clean_rejects_bad_arguments(runs: Path, args: list[str], message: str) -> None:
    with pytest.raises(UsageError, match=message):
        await run_dev("runs", "clean", *args)


async def test_without_yes_a_non_interactive_clean_refuses(runs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    old = make_run(runs, age=timedelta(days=8))
    with pytest.raises(UsageError, match="not removing 1 runs without confirmation; pass -y to confirm"):
        await run_dev("runs", "clean", "--older-than", "7d")
    assert capsys.readouterr().out == f"would remove: {old}\n"
    assert old.exists()


@pytest.mark.parametrize("answer", ["y\n", "YES\n"])
async def test_at_a_terminal_yes_removes(
    runs: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], answer: str
) -> None:
    old = make_run(runs, age=timedelta(days=8))
    monkeypatch.setattr(dev, "_interactive", lambda: True)
    monkeypatch.setattr("sys.stdin", io.StringIO(answer))

    assert await app.run_async(["runs", "clean", "--all"], result_action="return_value") == 0

    captured = capsys.readouterr()
    assert captured.out == f"would remove: {old}\nremoved: {old}\n"
    assert captured.err == "Remove 1 runs? [y/N] removed 1 runs\n"
    assert not old.exists()


@pytest.mark.parametrize("answer", ["n\n", "\n", "", "yep\n"])
async def test_at_a_terminal_anything_else_cancels(
    runs: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], answer: str
) -> None:
    old = make_run(runs, age=timedelta(days=8))
    monkeypatch.setattr(dev, "_interactive", lambda: True)
    monkeypatch.setattr("sys.stdin", io.StringIO(answer))

    assert await app.run_async(["runs", "clean", "--all"], result_action="return_value") == 1

    assert capsys.readouterr().err == "Remove 1 runs? [y/N] cancelled; nothing removed\n"
    assert old.exists()


async def test_nothing_to_remove_asks_nothing(runs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    make_run(runs, age=timedelta(days=1))
    await run_dev("runs", "clean", "--older-than", "7d")  # no -y needed, nothing matches
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "removed 0 runs\n")

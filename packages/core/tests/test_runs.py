import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import BaseModel

from otter_core.errors import ConfigError, OtterError, UsageError
from otter_core.paths import ROOT_ENV_VAR
from otter_core.runs.record import ComponentRecord, RunStarted
from otter_core.runs.recorder import RECORD_ENV_VAR, open_run, recording_enabled, runs_dir
from otter_core.runs.store import LATEST_LINK_NAME, find_runs, parse_age, remove_runs, select_runs


def pyproject(directory: Path, body: str) -> Path:
    (directory / "pyproject.toml").write_text(f"[tool.otter]\n{body}\n", encoding="utf-8")
    return directory


def lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


# --- the switch -----------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["1", "true", "YES", " on "])
def test_env_var_turns_recording_on(tmp_path: Path, value: str) -> None:
    assert recording_enabled(tmp_path, {RECORD_ENV_VAR: value}) is True


@pytest.mark.parametrize("value", ["0", "false", "No", "off"])
def test_env_var_turns_recording_off_even_when_pyproject_enables_it(tmp_path: Path, value: str) -> None:
    pyproject(tmp_path, "record = true")
    assert recording_enabled(tmp_path, {RECORD_ENV_VAR: value}) is False


def test_nearest_pyproject_that_sets_record_wins(tmp_path: Path) -> None:
    pyproject(tmp_path, "record = true")
    inner = tmp_path / "inner"
    inner.mkdir()
    pyproject(inner, 'root = "elsewhere"')  # doesn't set record, so the outer one applies
    assert recording_enabled(inner, {}) is True
    pyproject(inner, "record = false")
    assert recording_enabled(inner, {}) is False


def test_off_by_default(tmp_path: Path) -> None:
    assert recording_enabled(tmp_path, {}) is False
    assert recording_enabled(tmp_path, {RECORD_ENV_VAR: ""}) is False


def test_invalid_settings_are_config_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="OTTER_RECORD must be one of"):
        recording_enabled(tmp_path, {RECORD_ENV_VAR: "maybe"})
    pyproject(tmp_path, 'record = "yes"')
    with pytest.raises(ConfigError, match=r"\[tool.otter\] record must be true or false"):
        recording_enabled(tmp_path, {})


def test_runs_dir_needs_no_root_when_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(ROOT_ENV_VAR, raising=False)
    assert runs_dir() is None


# --- a run file -----------------------------------------------------------------------------


def test_a_run_is_one_file_named_by_its_id(tmp_path: Path) -> None:
    announce = io.StringIO()
    with open_run(tmp_path, argv=["otter", "x", "run"], announce=announce) as run:
        run.write(ComponentRecord(component="test:x", config={}))
    assert run.path is not None and run.path.name == f"{run.id}.jsonl"
    written = lines(run.path)
    assert [line["kind"] for line in written] == ["run", "component", "end"]
    assert written[0]["argv"] == ["otter", "x", "run"] and written[-1]["status"] == "ok"
    assert (tmp_path / LATEST_LINK_NAME).resolve() == run.path.resolve()
    assert announce.getvalue().splitlines() == [f"[run: {run.path}]", f"[run ok: {run.path}]"]


@pytest.mark.parametrize(
    ("raised", "status", "error"),
    [(OtterError("bad input"), "error", "bad input"), (ValueError("bug"), "error", "ValueError: bug"), (KeyboardInterrupt(), "interrupted", None)],
)
def test_the_end_line_records_how_it_ended(tmp_path: Path, raised: BaseException, status: str, error: str | None) -> None:
    with pytest.raises(type(raised)), open_run(tmp_path, argv=[]) as run:
        raise raised
    assert run.path is not None
    assert lines(run.path)[-1] == {**lines(run.path)[-1], "status": status, "error": error}


def test_without_recording_lines_are_only_echoed(tmp_path: Path) -> None:
    echoed: list[BaseModel] = []
    with open_run(None, argv=[], echo=echoed.append) as run:
        run.write(ComponentRecord(component="test:x", config={}))
    assert run.path is None
    assert [line.model_dump()["kind"] for line in echoed] == ["run", "component", "end"]


# --- the store ------------------------------------------------------------------------------


def make_run(runs: Path, *, age: timedelta, status: str | None = "ok", component: str = "test:x") -> Path:
    started = datetime.now(UTC) - age
    with open_run(runs, argv=[]) as run:
        run.write(ComponentRecord(component=component, config={}))
    assert run.path is not None
    text = run.path.read_text().splitlines()
    first = RunStarted.model_validate_json(text[0]).model_copy(update={"started_at": started})
    body = [first.model_dump_json(), *text[1:-1]]
    if status is not None:
        body.append(text[-1].replace('"status":"ok"', f'"status":"{status}"'))
    run.path.write_text("\n".join(body) + "\n")
    return run.path


def test_find_runs_newest_first_and_only_verifiable_ones(tmp_path: Path) -> None:
    old = make_run(tmp_path, age=timedelta(days=2))
    new = make_run(tmp_path, age=timedelta(minutes=1), status="error", component="test:y")
    (tmp_path / "notes.jsonl").write_text("{}\n")
    (tmp_path / "chat-completions" / "stream" / "20261209-224355-old-run12345").mkdir(parents=True)  # older layout: left alone
    (tmp_path / "00000000-0000-4000-8000-000000000000.jsonl").write_text('{"kind":"run","id":"other","argv":[],"started_at":"2026-01-01T00:00:00Z"}\n')

    found = find_runs(tmp_path)
    assert [run.path for run in found] == [new, old]
    assert (found[0].status, found[0].component, found[0].actions) == ("error", "test:y", 0)
    assert [run.path for run in find_runs(tmp_path, status=["ok"])] == [old]
    assert [run.path for run in find_runs(tmp_path, component="test:y")] == [new]


def test_select_keep_and_older_than(tmp_path: Path) -> None:
    paths = [make_run(tmp_path, age=timedelta(days=days)) for days in (1, 2, 3, 4)]
    found = find_runs(tmp_path)
    now = datetime.now(UTC)
    assert [run.path for run in select_runs(found, now=now, keep=2)] == paths[2:]
    assert [run.path for run in select_runs(found, now=now, older_than=timedelta(days=2, hours=12))] == paths[2:]


def test_a_run_without_an_end_may_still_be_running(tmp_path: Path) -> None:
    make_run(tmp_path, age=timedelta(minutes=5), status=None)
    make_run(tmp_path, age=timedelta(hours=5), status=None)
    now = datetime.now(UTC)
    assert [run.may_be_running(now) for run in find_runs(tmp_path)] == [True, False]
    assert {run.status for run in find_runs(tmp_path)} == {"running"}


def test_removing_repairs_latest(tmp_path: Path) -> None:
    old = make_run(tmp_path, age=timedelta(days=2))
    make_run(tmp_path, age=timedelta(days=1))
    found = find_runs(tmp_path)
    remove_runs(tmp_path, found[:1])  # the newest, which latest points at
    assert (tmp_path / LATEST_LINK_NAME).resolve() == old.resolve()
    remove_runs(tmp_path, find_runs(tmp_path))
    assert not (tmp_path / LATEST_LINK_NAME).is_symlink()


def test_parse_age() -> None:
    assert parse_age("30m") == timedelta(minutes=30) and parse_age(" 2W ") == timedelta(weeks=2)
    with pytest.raises(UsageError):
        parse_age("soon")

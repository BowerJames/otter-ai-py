import asyncio
import io
import json
import re
from pathlib import Path

import pytest
from pydantic import BaseModel, SecretStr

from otter_core.errors import ConfigError, OtterError
from otter_core.paths import ROOT_ENV_VAR
from otter_core.runs import recorder
from otter_core.runs.record import RunRecord
from otter_core.runs.recorder import RECORD_ENV_VAR, open_run, recording_enabled, runs_dir

ID_PATTERN = re.compile(r"^\d{8}-\d{6}-[a-z0-9-]+-[a-z0-9]{8}$")


class Config(BaseModel):
    model: str
    api_key: SecretStr
    temperature: float = 1.0


class Event(BaseModel):
    text: str


CONFIG = Config(model="m", api_key=SecretStr("sk-secret"))


def pyproject(directory: Path, body: str) -> Path:
    (directory / "pyproject.toml").write_text(f"[tool.otter]\n{body}\n", encoding="utf-8")
    return directory


def run_folder(runs: Path) -> Path:
    with open_run(runs, package="pkg", command="cmd", ref="my-config", config=CONFIG, argv=["otter"]) as run:
        assert run.path is not None
        return run.path


# --- the switch -----------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["1", "true", "YES", " on "])
def test_env_var_turns_recording_on(tmp_path: Path, value: str) -> None:
    assert recording_enabled(tmp_path, {RECORD_ENV_VAR: value}) is True


@pytest.mark.parametrize("value", ["0", "false", "No", "off"])
def test_env_var_turns_recording_off_even_when_pyproject_enables_it(tmp_path: Path, value: str) -> None:
    pyproject(tmp_path, "record = true")
    assert recording_enabled(tmp_path, {RECORD_ENV_VAR: value}) is False


def test_pyproject_setting_applies_below_it(tmp_path: Path) -> None:
    pyproject(tmp_path, "record = true")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    assert recording_enabled(nested, {}) is True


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


def test_invalid_env_value_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="OTTER_RECORD must be one of"):
        recording_enabled(tmp_path, {RECORD_ENV_VAR: "maybe"})


def test_non_boolean_pyproject_value_is_a_config_error(tmp_path: Path) -> None:
    pyproject(tmp_path, 'record = "yes"')
    with pytest.raises(ConfigError, match=r"\[tool.otter\] record must be true or false"):
        recording_enabled(tmp_path, {})


def test_runs_dir_needs_no_root_when_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(ROOT_ENV_VAR, raising=False)
    assert runs_dir() is None


def test_runs_dir_is_under_the_root_when_on(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(RECORD_ENV_VAR, "1")
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path / "root"))
    assert runs_dir() == (tmp_path / "root" / "runs").resolve()


# --- recording ------------------------------------------------------------------------------


def test_disabled_run_writes_nothing(tmp_path: Path) -> None:
    out = io.StringIO()
    with open_run(None, package="pkg", command="cmd", ref="x", config=CONFIG, argv=[], announce=out) as run:
        run.record(Event(text="ignored"))
    assert run.path is None
    assert run.id is None
    assert out.getvalue() == ""
    assert list(tmp_path.iterdir()) == []


def test_run_writes_config_events_and_record(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    out = io.StringIO()
    with open_run(
        runs, package="pkg", command="cmd", ref="my-config", config=CONFIG, argv=["otter", "pkg"], announce=out
    ) as run:
        assert run.path is not None
        assert json.loads((run.path / "run.json").read_text())["status"] == "running"
        run.record(Event(text="a"))
        run.record(Event(text="b"))

    path = run.path
    assert path.parent == runs / "pkg" / "cmd"
    assert ID_PATTERN.match(path.name)
    assert path.name.split("-")[2:-1] == ["my", "config"]
    assert out.getvalue() == f"[run: {path}]\n[run ok: {path}]\n"
    assert (path / "events.jsonl").read_text().splitlines() == ['{"text":"a"}', '{"text":"b"}']
    # only what was given: an unset default left out would replay the same, one filled in might not
    assert json.loads((path / "config.json").read_text()) == {"model": "m", "api_key": "**********"}
    assert "sk-secret" not in "".join(p.read_text() for p in path.iterdir())

    record = RunRecord.model_validate_json((path / "run.json").read_text())
    assert record.id == path.name == run.id
    assert (record.package, record.command, record.config, record.argv) == ("pkg", "cmd", "my-config", ["otter", "pkg"])
    assert (record.status, record.error, record.events) == ("ok", None, 2)
    assert record.ended_at is not None
    assert record.duration_seconds is not None and record.duration_seconds >= 0


def test_latest_points_at_the_newest_run(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    first = run_folder(runs)
    assert (runs / "latest").resolve() == first.resolve()
    second = run_folder(runs)
    assert (runs / "latest").is_symlink()
    assert (runs / "latest").resolve() == second.resolve()
    assert not list(runs.glob(".latest-*"))


@pytest.mark.parametrize(
    ("ref", "slug"),
    [
        ("hello", "hello"),
        ("Weather Call", "weather-call"),
        ("configs/stream/zai-tool-call.yaml", "zai-tool-call"),
        ("v1.2", "v1-2"),
        ("___", "run"),
    ],
)
def test_config_name_in_the_id(ref: str, slug: str) -> None:
    assert recorder._slug(ref) == slug


def test_id_collision_picks_a_new_suffix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    suffixes = iter(["aaaaaaaa", "aaaaaaaa", "bbbbbbbb"])
    monkeypatch.setattr(recorder, "_suffix", lambda: next(suffixes))
    runs = tmp_path / "runs"
    monkeypatch.setattr(recorder, "point_latest", lambda runs, path: None)
    first = run_folder(runs)
    second = run_folder(runs)
    assert first.name.endswith("-aaaaaaaa")
    assert second.name.endswith("-bbbbbbbb")


def test_suffix_is_eight_lowercase_letters_or_digits() -> None:
    assert re.fullmatch(r"[a-z0-9]{8}", recorder._suffix())


def test_otter_error_is_recorded_and_raised(tmp_path: Path) -> None:
    with pytest.raises(OtterError, match="bad request"):
        with open_run(tmp_path, package="p", command="c", ref="x", config=CONFIG, argv=[]) as run:
            run.record(Event(text="partial"))
            raise OtterError("bad request")
    assert run.path is not None
    record = RunRecord.model_validate_json((run.path / "run.json").read_text())
    assert (record.status, record.error, record.events) == ("error", "bad request", 1)


def test_bug_is_recorded_with_its_type(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        with open_run(tmp_path, package="p", command="c", ref="x", config=CONFIG, argv=[]) as run:
            raise KeyError("missing")
    assert run.path is not None
    record = RunRecord.model_validate_json((run.path / "run.json").read_text())
    assert (record.status, record.error) == ("error", "KeyError: 'missing'")


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), asyncio.CancelledError()])
def test_interruption_is_recorded(tmp_path: Path, exc: BaseException) -> None:
    with pytest.raises(type(exc)):
        with open_run(tmp_path, package="p", command="c", ref="x", config=CONFIG, argv=[]) as run:
            raise exc
    assert run.path is not None
    record = RunRecord.model_validate_json((run.path / "run.json").read_text())
    assert (record.status, record.error) == ("interrupted", None)


@pytest.mark.parametrize(
    ("exc", "status"), [(OtterError("bad"), "error"), (KeyError("k"), "error"), (KeyboardInterrupt(), "interrupted")]
)
def test_closing_line_reports_the_outcome(tmp_path: Path, exc: BaseException, status: str) -> None:
    out = io.StringIO()
    with pytest.raises(type(exc)):
        with open_run(tmp_path, package="p", command="c", ref="x", config=CONFIG, argv=[], announce=out) as run:
            raise exc
    assert out.getvalue().splitlines() == [f"[run: {run.path}]", f"[run {status}: {run.path}]"]

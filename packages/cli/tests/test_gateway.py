from pathlib import Path

import pytest

from otter_cli.main import build_app, main
from otter_core.paths import ROOT_ENV_VAR


def otter(*args: str) -> int:
    """Run the `otter` command as a shell would, returning its exit code."""
    try:
        main(list(args))
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def test_a_component_run_builds_it_and_calls_the_actions_in_order(
    references: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ROOT_ENV_VAR, str(references))

    code = otter("example:otter", "run", "-a", "example:greet-twice", "--action", "example:greeted")

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.splitlines() == ['["Hi, otter!", "Hi, otter!"]', "2"]
    assert "[action 1: example:greet-twice · greet]" in captured.err


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["example:otter"], "say what to do with example:otter: otter example:otter run --action <action>"),
        (["example:otter", "build"], "'build' is not something to do with one (try: run)"),
        (["example:missing", "run", "-a", "example:greeted"], "no component 'example:missing'"),
        (["example:otter", "run", "-a", "example:nope"], "no action 'example:nope'"),
    ],
)
def test_mistakes_exit_2_with_a_message(
    references: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], args: list[str], message: str
) -> None:
    monkeypatch.setenv(ROOT_ENV_VAR, str(references))
    assert otter(*args) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and message in err


def test_a_package_name_runs_that_packages_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert otter("model-catalog", "--help") == 0
    assert "update" in capsys.readouterr().out


async def test_schema_check_passes_on_committed_snapshots() -> None:
    assert await build_app().run_async(["dev", "schemas", "--check"], result_action="return_value") == 0


async def test_dev_root_resolves_to_repo_local(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = Path(__file__).parents[3]
    monkeypatch.delenv("OTTER_ROOT", raising=False)
    monkeypatch.chdir(repo / "packages")

    await build_app().run_async(["dev", "root"], result_action="return_value")

    captured = capsys.readouterr()
    assert captured.out == f"{repo / 'local'}\n"
    assert captured.err == f"from: {repo / 'pyproject.toml'}\n"


def test_otter_errors_exit_2_with_a_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("OTTER_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    assert otter("dev", "root") == 2
    assert capsys.readouterr().err.startswith("error: no local root directory configured")

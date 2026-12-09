from pathlib import Path

import pytest

from otter_cli.main import build_app, main


async def test_routes_to_package_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = tmp_path / "greet.yaml"
    config.write_text("name: gateway\n", encoding="utf-8")

    await build_app().run_async(["example", "greet", str(config)], result_action="return_value")

    assert capsys.readouterr().out == "Hello, gateway!\n"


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

    with pytest.raises(SystemExit) as exc_info:
        main(["dev", "root"])

    assert exc_info.value.code == 2
    assert capsys.readouterr().err.startswith("error: no local root directory configured")

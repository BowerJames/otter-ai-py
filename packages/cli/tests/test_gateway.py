from pathlib import Path

import pytest

from otter_cli.main import build_app


async def test_routes_to_package_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = tmp_path / "greet.yaml"
    config.write_text("name: gateway\n", encoding="utf-8")

    await build_app().run_async(["example", "greet", str(config)], result_action="return_value")

    assert capsys.readouterr().out == "Hello, gateway!\n"


async def test_schema_check_passes_on_committed_snapshots() -> None:
    assert await build_app().run_async(["dev", "schemas", "--check"], result_action="return_value") == 0

from pathlib import Path

import pytest

from otter_core.config import ConfigError, load_config
from otter_core.paths import ROOT_ENV_VAR
from otter_example.cli import app
from otter_example.config import GreetConfig

REFERENCE_CONFIGS = Path(__file__).parents[1] / "configs"


async def test_greet_by_config_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path))
    config_dir = tmp_path / "commands" / "example" / "greet"
    config_dir.mkdir(parents=True)
    (config_dir / "tester.yaml").write_text("name: tester\ntimes: 2\n", encoding="utf-8")

    await app.run_async(["greet", "tester"], result_action="return_value")

    assert capsys.readouterr().out == "Hello, tester!\nHello, tester!\n"


async def test_greet_by_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = tmp_path / "anywhere.yaml"
    config.write_text("name: path\n", encoding="utf-8")

    await app.run_async(["greet", str(config)], result_action="return_value")

    assert capsys.readouterr().out == "Hello, path!\n"


async def test_greet_rejects_invalid_config(tmp_path: Path) -> None:
    config = tmp_path / "greet.yaml"
    config.write_text("name: tester\ntimes: 99\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="less than or equal to 10"):
        await app.run_async(["greet", str(config)], result_action="return_value")


@pytest.mark.parametrize("path", sorted((REFERENCE_CONFIGS / "commands" / "greet").iterdir()), ids=lambda p: p.name)
def test_reference_greet_configs_are_valid(path: Path) -> None:
    load_config(path, GreetConfig)

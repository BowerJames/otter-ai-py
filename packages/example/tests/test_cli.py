from pathlib import Path

import pytest

from otter_core.config import ConfigError, load_config
from otter_example.cli import app
from otter_example.config import GreetConfig

CONFIGS_DIR = Path(__file__).parents[1] / "configs"


async def test_greet_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = tmp_path / "greet.yaml"
    config.write_text("name: tester\ntimes: 2\n", encoding="utf-8")

    await app.run_async(["greet", str(config)], result_action="return_value")

    assert capsys.readouterr().out == "Hello, tester!\nHello, tester!\n"


async def test_greet_command_rejects_invalid_config(tmp_path: Path) -> None:
    config = tmp_path / "greet.yaml"
    config.write_text("name: tester\ntimes: 99\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="less than or equal to 10"):
        await app.run_async(["greet", str(config)], result_action="return_value")


@pytest.mark.parametrize("path", sorted(CONFIGS_DIR.glob("greet.*")), ids=lambda p: p.name)
def test_committed_configs_are_valid(path: Path) -> None:
    load_config(path, GreetConfig)

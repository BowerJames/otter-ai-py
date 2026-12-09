import pytest

from otter_cli.main import greet, run


async def test_greet() -> None:
    assert await greet("otter") == "Hello, otter!"


async def test_run_prints_greeting(capsys: pytest.CaptureFixture[str]) -> None:
    assert await run(["--name", "otter"]) == 0
    assert capsys.readouterr().out == "Hello, otter!\n"

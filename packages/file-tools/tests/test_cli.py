import json
from pathlib import Path

import pytest

from otter_core.config import ConfigError, load_config
from otter_core.paths import ROOT_ENV_VAR
from otter_core.runs.recorder import RECORD_ENV_VAR
from otter_file_tools.cli import PACKAGE, app
from otter_file_tools.config import CallConfig, FileToolset
from otter_tools.events import CallResult
from otter_tools.service import ToolsError

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A local root with a toolset component over notes/, and call configs that use it."""
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "todo.md").write_text("- buy milk\n", encoding="utf-8")
    root = tmp_path / "root"
    (root / "components" / PACKAGE / "toolset").mkdir(parents=True)
    (root / "components" / PACKAGE / "toolset" / "notes.yaml").write_text(f"root: {notes}\n", encoding="utf-8")
    calls = root / "commands" / PACKAGE / "call"
    calls.mkdir(parents=True)
    (calls / "todo.yaml").write_text("toolset: notes\ntool: read_file\narguments: {path: todo.md}\n", encoding="utf-8")
    (calls / "missing.yaml").write_text("toolset: notes\ntool: read_file\narguments: {path: nope.md}\n", encoding="utf-8")
    (calls / "unknown.yaml").write_text("toolset: notes\ntool: delete_file\n", encoding="utf-8")
    (calls / "inline.yaml").write_text(
        f"toolset: {{root: {notes}, tools: [list_files]}}\ntool: list_files\narguments: '{{}}'\n", encoding="utf-8"
    )
    monkeypatch.setenv(ROOT_ENV_VAR, str(root))
    return root


async def run(*args: str) -> None:
    await app.run_async(list(args), result_action="return_value")


async def test_call_prints_what_a_model_would_see(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    await run("call", "todo")
    captured = capsys.readouterr()
    assert captured.out == "- buy milk\n\n"
    assert captured.err.startswith('[details: {"path": "todo.md", "bytes": 11, "truncated": false}]\n[read_file: ok · ')


async def test_a_tool_failure_is_output_not_a_command_error(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    await run("call", "missing", "--json")
    result = CallResult.model_validate_json(capsys.readouterr().out)
    assert (result.output, result.is_error) == ("no such file: nope.md", True)


async def test_an_unknown_tool_is_a_command_error(root: Path) -> None:
    with pytest.raises(ToolsError, match="no tool named 'delete_file' in this toolset"):
        await run("call", "unknown")


async def test_inline_toolset_and_json_arguments(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    await run("call", "inline")
    assert capsys.readouterr().out == "todo.md\n"


async def test_the_run_records_the_toolset_and_the_result(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(RECORD_ENV_VAR, "1")
    await run("call", "todo")
    [run_dir] = (root / "runs" / PACKAGE / "call").iterdir()
    recorded = json.loads((run_dir / "config.json").read_text())
    assert recorded["toolset"]["root"].endswith("notes")  # the component, in place of its name
    [event] = (run_dir / "events.jsonl").read_text().splitlines()
    assert CallResult.model_validate_json(event).output == "- buy milk\n"


async def test_a_missing_toolset_is_named(root: Path) -> None:
    (root / "commands" / PACKAGE / "call" / "lost.yaml").write_text("toolset: gone\ntool: read_file\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"no config named 'gone' .*\(available: notes\)"):
        await run("call", "lost")


@pytest.mark.parametrize("path", sorted((CONFIGS / "components" / "toolset").iterdir()), ids=lambda p: p.name)
def test_reference_toolsets_load(path: Path) -> None:
    load_config(path, FileToolset)


@pytest.mark.parametrize("path", sorted((CONFIGS / "commands" / "call").iterdir()), ids=lambda p: p.name)
def test_reference_calls_load_and_name_reference_toolsets(path: Path) -> None:
    config = load_config(path, CallConfig)
    assert isinstance(config.toolset, str)
    load_config(CONFIGS / "components" / "toolset" / f"{config.toolset}.yaml", FileToolset)

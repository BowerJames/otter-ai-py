"""The toolset factory as a component, and the actions that observe a built toolset."""

import io
import json
from pathlib import Path

import pytest

from otter_core.components import check, load_component
from otter_core.config import ConfigError
from otter_core.paths import ACTIONS_DIR, COMPONENTS_DIR
from otter_core.runner import run_component

REFERENCE = Path(__file__).parents[1] / "configs" / COMPONENTS_DIR / "toolset" / "repo.yaml"


def toolset(root: Path, folder: Path, **settings: object) -> Path:
    path = root / COMPONENTS_DIR / "notes.json"
    path.write_text(json.dumps({"component": "file-tools:toolset", "config": {"root": str(folder), **settings}}))
    return path


async def results(root: Path, component: Path, actions: list[str]) -> list[object]:
    out = io.StringIO()
    await run_component(str(component), actions, root=root, runs=root / "runs", argv=[], as_json=False, out=out, err=io.StringIO())
    (path,) = (root / "runs").glob("*.jsonl")
    return [line["value"] for line in map(json.loads, path.read_text().splitlines()) if line["kind"] == "result"]


def test_the_reference_toolset_checks(references: Path) -> None:
    check(load_component(REFERENCE, components_dir=references / COMPONENTS_DIR))


async def test_call_and_definitions_observe_a_built_toolset(references: Path, tmp_path: Path) -> None:
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "a.md").write_text("alpha\n")
    (folder / ".env").write_text("hidden\n")  # a secret file is never listed
    component = toolset(references, folder, tools=["list_files", "read_file"])

    definitions, listed = await results(references, component, ["file-tools:definitions", "file-tools:list-top"])

    assert isinstance(definitions, list) and [each["name"] for each in definitions] == ["list_files", "read_file"]
    assert isinstance(listed, dict)
    assert (listed["tool"], listed["output"], listed["is_error"]) == ("list_files", "a.md", False)


async def test_arguments_of_a_call_action_are_checked_before_the_run(references: Path, tmp_path: Path) -> None:
    (references / ACTIONS_DIR / "bad.yaml").write_text("method: call\nargs: {tool: read_file}\n")
    with pytest.raises(ConfigError, match="tool"):
        await results(references, toolset(references, tmp_path), ["bad"])


def test_the_root_must_be_absolute(tmp_path: Path) -> None:
    path = tmp_path / "t.yaml"
    path.write_text("component: file-tools:toolset\nconfig: {root: notes}\n")
    with pytest.raises(ConfigError, match="must be an absolute path"):
        check(load_component(path, components_dir=tmp_path))

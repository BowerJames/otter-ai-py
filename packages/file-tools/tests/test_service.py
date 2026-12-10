from pathlib import Path

import pytest
from pydantic import JsonValue

from otter_agent_loop.interfaces import Tool, ToolOutput
from otter_file_tools.config import FileToolset
from otter_file_tools.service import FileToolsError, build_toolset


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """notes/ with text, a binary, a secret, a skipped folder, and a symlink out of the root."""
    root = tmp_path / "notes"
    (root / "ideas").mkdir(parents=True)
    (root / "todo.md").write_text("- buy milk\n- write tests\n", encoding="utf-8")
    (root / "ideas" / "agent.md").write_text("Agents loop over tools.\nTools are typed.\n", encoding="utf-8")
    (root / "image.png").write_bytes(b"\x89PNG\0\0data")
    (root / ".env").write_text("TOKEN=sk-secret\n", encoding="utf-8")
    (root / "ideas" / ".env.local").write_text("TOKEN=sk-secret\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "HEAD").write_text("tools are typed\n", encoding="utf-8")
    (tmp_path / "outside.md").write_text("Tools outside\n", encoding="utf-8")
    (root / "escape.md").symlink_to(tmp_path / "outside.md")
    return root


def tools_for(root: Path, **settings: object) -> dict[str, Tool]:
    return {tool.definition.name: tool for tool in build_toolset(FileToolset.model_validate({"root": root, **settings}))}


async def run(root: Path, name: str, arguments: dict[str, JsonValue]) -> ToolOutput:
    return await tools_for(root)[name](arguments)


async def test_read_file(root: Path) -> None:
    output = await run(root, "read_file", {"path": "todo.md"})
    assert output == ToolOutput(
        output="- buy milk\n- write tests\n", details={"path": "todo.md", "bytes": 25, "truncated": False}
    )
    cut = await run(root, "read_file", {"path": "ideas/agent.md", "max_bytes": 6})
    assert cut.output == "Agents\n[truncated: showing 6 of 41 bytes]"
    assert cut.details == {"path": "ideas/agent.md", "bytes": 41, "truncated": True}


@pytest.mark.parametrize(
    ("path", "message"),
    [
        (".env", "refused: .env holds secrets"),
        ("ideas/.env.local", "refused: ideas/.env.local holds secrets"),
        ("../outside.md", "../outside.md is outside the root"),
        ("escape.md", "escape.md is outside the root"),
        ("/etc/hostname", "/etc/hostname is absolute; paths are relative to the root"),
        ("ideas", "ideas is a folder; use list_files"),
        ("missing.md", "no such file: missing.md"),
        ("image.png", "image.png is not a text file"),
    ],
)
async def test_read_file_refusals(root: Path, path: str, message: str) -> None:
    output = await run(root, "read_file", {"path": path})
    assert output.is_error and output.output == message


async def test_list_files(root: Path) -> None:
    top = await run(root, "list_files", {})
    assert top.output == "ideas/\nimage.png\ntodo.md"  # no secrets, no skipped folders, no escaping symlink
    everything = await run(root, "list_files", {"pattern": "**/*.md"})
    assert everything.output == "ideas/agent.md\ntodo.md"
    assert everything.details == {"count": 2, "truncated": False}
    inside = await run(root, "list_files", {"path": "ideas"})
    assert inside.output == "ideas/agent.md"
    assert (await run(root, "list_files", {"pattern": "../*"})).is_error
    assert (await run(root, "list_files", {"path": "nowhere"})).output == "no such folder: nowhere"


async def test_search_files(root: Path) -> None:
    output = await run(root, "search_files", {"pattern": "(?i)tools"})
    assert output.output == "ideas/agent.md:1: Agents loop over tools.\nideas/agent.md:2: Tools are typed."
    assert output.details == {"matches": 2, "files_searched": 2, "truncated": False}
    limited = await run(root, "search_files", {"pattern": "^", "glob": "*.md", "max_matches": 1})
    assert limited.output == "todo.md:1: - buy milk\n[stopped at 1 matches]"
    assert (await run(root, "search_files", {"pattern": "sk-secret"})).output == "(no matches)"
    bad = await run(root, "search_files", {"pattern": "("})
    assert bad.is_error and bad.output.startswith("invalid regular expression")


async def test_skip_is_configurable(root: Path) -> None:
    output = await tools_for(root, skip=[])["search_files"]({"pattern": "typed"})
    assert output.output == ".git/HEAD:1: tools are typed\nideas/agent.md:2: Tools are typed."


def test_a_toolset_chooses_its_tools_and_needs_a_folder(root: Path, tmp_path: Path) -> None:
    assert list(tools_for(root)) == ["read_file", "list_files", "search_files"]
    assert list(tools_for(root, tools=["search_files"])) == ["search_files"]
    with pytest.raises(FileToolsError, match="root is not a folder"):
        tools_for(tmp_path / "missing")


def test_definitions_describe_only_the_arguments(root: Path) -> None:
    definition = tools_for(root)["read_file"].definition
    assert definition.description is not None and definition.description.startswith("Read a text file")
    assert definition.parameters is not None
    assert set(definition.parameters["properties"]) == {"path", "max_bytes"}  # type: ignore[arg-type]  # a JSON object

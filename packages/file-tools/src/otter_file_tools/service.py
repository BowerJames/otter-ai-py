"""Read-only file tools, confined to a toolset's root folder.

    tools = build_toolset(FileToolset(root=Path("/abs/notes")))     # Tools: agent-loop Tools

As a component (the `toolset` factory builds the same):

    component: file-tools:toolset
    config: {root: /abs/notes, tools: [read_file, list_files]}

Every path a model gives is relative to the root, and is refused if it resolves outside it
(`..`, an absolute path, a symlink out). Secret files (.env, .env.*) are never read, listed or
searched, and the toolset's `skip` folders are never listed into or searched.
"""

import fnmatch
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

from pydantic import Field

from otter_agent_loop.interfaces import ToolOutput
from otter_core.components import factory
from otter_core.config import AbsolutePath
from otter_core.errors import OtterError
from otter_file_tools.config import SKIP, FileToolset
from otter_tools import service as tools
from otter_tools.service import ToolError, Tools, tool

__all__ = ["TOOLS", "FileToolsError", "build_toolset", "list_files", "read_file", "search_files", "toolset"]

MAX_LIST = 500
MAX_SEARCH_FILE_BYTES = 2_000_000
MAX_LINE_CHARS = 300
SECRET_FILES = (".env", ".env.*")


class FileToolsError(OtterError):
    """A file toolset that can't be built, e.g. a root that is not a folder."""


def build_toolset(toolset: FileToolset) -> Tools:
    """The file tools `toolset` chooses, bound to it with its root resolved (symlinks followed)."""
    root = toolset.root.resolve()
    if not root.is_dir():
        raise FileToolsError(f"the toolset's root is not a folder: {toolset.root}")
    return tools.build_toolset(toolset.model_copy(update={"root": root}), TOOLS)


@factory
def toolset(
    root: Annotated[
        AbsolutePath,
        Field(
            description=(
                "The folder the tools may read, as an absolute path: paths a model gives are relative "
                "to it, and nothing outside it (even through a symlink) can be read."
            )
        ),
    ],
    skip: Annotated[
        list[Annotated[str, Field(min_length=1)]],
        Field(description="Folder names that listing and searching never go into."),
    ] = list(SKIP),  # noqa: B008  # validated into a fresh list for each component
    tools: Annotated[
        list[Annotated[str, Field(min_length=1)]] | None,
        Field(description="Which tools to give a model, by name: read_file, list_files, search_files. Omit for all."),
    ] = None,
) -> Tools:
    """Read-only file tools confined to `root`: read_file, list_files and search_files. Secret
    files are never read, listed or searched."""
    return build_toolset(FileToolset(root=root, skip=skip, tools=tools))


@tool
async def read_file(
    path: Annotated[str, Field(min_length=1, description="The file, relative to the root.")],
    max_bytes: Annotated[int, Field(ge=1, le=200_000, description="Read at most this many bytes.")] = 50_000,
    *,
    ctx: FileToolset,
) -> ToolOutput:
    """Read a text file under the root. Long files are cut at max_bytes, and the output says so."""
    target = _inside(ctx, path)
    if _is_secret(target):
        raise ToolError(f"refused: {path} holds secrets")
    if target.is_dir():
        raise ToolError(f"{path} is a folder; use list_files")
    if not target.is_file():
        raise ToolError(f"no such file: {path}")
    data = target.read_bytes()
    if b"\0" in data[:8192]:
        raise ToolError(f"{path} is not a text file")
    truncated = len(data) > max_bytes
    text = data[:max_bytes].decode("utf-8", errors="replace")
    if truncated:
        text += f"\n[truncated: showing {max_bytes} of {len(data)} bytes]"
    return ToolOutput(output=text, details={"path": _shown(ctx, target), "bytes": len(data), "truncated": truncated})


@tool
async def list_files(
    path: Annotated[str, Field(description="The folder to list, relative to the root.")] = ".",
    pattern: Annotated[
        str, Field(description="A glob relative to that folder: * for its entries, **/* for everything below it.")
    ] = "*",
    *,
    ctx: FileToolset,
) -> ToolOutput:
    """List files and folders under the root (folders end in /), sorted, at most 500."""
    folder = _folder(ctx, path)
    if ".." in Path(pattern).parts or Path(pattern).is_absolute():
        raise ToolError("the pattern must stay inside the folder: no .. and no absolute paths")
    if "**" in pattern:  # recursive: walk the tree, never entering skipped folders
        candidates: Iterator[Path] = (
            entry for entry in _walk(ctx, folder) if entry.relative_to(folder).full_match(pattern)
        )
    else:
        candidates = folder.glob(pattern)
    found = sorted(entry for entry in candidates if _visible(ctx, entry))
    shown = [_shown(ctx, entry) + ("/" if entry.is_dir() else "") for entry in found[:MAX_LIST]]
    truncated = len(found) > MAX_LIST
    text = "\n".join(shown) if shown else "(nothing matches)"
    if truncated:
        text += f"\n[truncated: showing {MAX_LIST} of {len(found)}]"
    return ToolOutput(output=text, details={"count": len(found), "truncated": truncated})


@tool
async def search_files(
    pattern: Annotated[str, Field(min_length=1, description="A Python regular expression, matched per line.")],
    path: Annotated[str, Field(description="The folder to search, relative to the root.")] = ".",
    glob: Annotated[str, Field(description="Only files whose path below that folder matches this glob.")] = "**/*",
    max_matches: Annotated[int, Field(ge=1, le=500, description="Stop after this many matching lines.")] = 100,
    *,
    ctx: FileToolset,
) -> ToolOutput:
    """Search the text files under the root for lines matching a regular expression. Each match
    is shown as path:line: text."""
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        raise ToolError(f"invalid regular expression: {exc}") from exc
    folder = _folder(ctx, path)
    matches: list[str] = []
    searched = 0
    truncated = False
    for file in sorted(_walk(ctx, folder)):
        if not file.is_file() or not _visible(ctx, file) or not file.relative_to(folder).full_match(glob):
            continue
        if file.stat().st_size > MAX_SEARCH_FILE_BYTES:
            continue
        data = file.read_bytes()
        if b"\0" in data[:8192]:
            continue
        searched += 1
        for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), start=1):
            if regex.search(line):
                if len(matches) == max_matches:
                    truncated = True
                    break
                matches.append(f"{_shown(ctx, file)}:{number}: {line.strip()[:MAX_LINE_CHARS]}")
        if truncated:
            break
    text = "\n".join(matches) if matches else "(no matches)"
    if truncated:
        text += f"\n[stopped at {max_matches} matches]"
    return ToolOutput(output=text, details={"matches": len(matches), "files_searched": searched, "truncated": truncated})


TOOLS = (read_file, list_files, search_files)
"""Every file tool, in the order a toolset without a choice gives them."""


def _inside(ctx: FileToolset, path: str) -> Path:
    if Path(path).is_absolute():
        raise ToolError(f"{path} is absolute; paths are relative to the root")
    target = (ctx.root / path).resolve()
    if not target.is_relative_to(ctx.root):
        raise ToolError(f"{path} is outside the root")
    return target


def _folder(ctx: FileToolset, path: str) -> Path:
    folder = _inside(ctx, path)
    if not folder.is_dir():
        raise ToolError(f"no such folder: {path}")
    return folder


def _walk(ctx: FileToolset, folder: Path) -> Iterator[Path]:
    """Every folder and file below `folder`, without entering skipped folders or following
    symlinked folders."""
    for directory, folders, files in os.walk(folder):
        folders[:] = [name for name in folders if name not in ctx.skip]
        base = Path(directory)
        yield from (base / name for name in folders)
        yield from (base / name for name in files)


def _visible(ctx: FileToolset, entry: Path) -> bool:
    """Inside the root, not secret, and not in a skipped folder."""
    resolved = entry.resolve()
    if not resolved.is_relative_to(ctx.root) or _is_secret(entry):
        return False
    return not any(part in ctx.skip for part in entry.relative_to(ctx.root).parts)


def _is_secret(path: Path) -> bool:
    return any(fnmatch.fnmatch(path.name, pattern) for pattern in SECRET_FILES)


def _shown(ctx: FileToolset, path: Path) -> str:
    shown = path.relative_to(ctx.root).as_posix()
    return shown or "."

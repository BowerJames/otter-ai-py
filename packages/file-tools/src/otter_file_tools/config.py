"""The package's input contract: the file toolset component, and the `call` command's config.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from pathlib import Path
from typing import Annotated

from pydantic import Field, JsonValue

from otter_core.config import BaseConfig
from otter_tools.config import Toolset

__all__ = ["CallConfig", "FileToolset"]


class FileToolset(Toolset):
    """A toolset component: read-only file tools confined to one folder. It is also the context
    every file tool is bound to. local/components/file-tools/toolset/<name>.yaml holds one."""

    root: Path = Field(
        description=(
            "The folder the tools may read: paths are relative to it, and nothing outside it (even "
            "through a symlink) can be read. A relative root is relative to where the command runs."
        )
    )
    skip: list[Annotated[str, Field(min_length=1)]] = Field(
        default_factory=lambda: [".git", ".venv", "node_modules", "__pycache__"],
        description="Folder names that listing and searching never go into.",
    )


class CallConfig(BaseConfig):
    """Configuration for `otter file-tools call`: one tool call made directly, without a model."""

    toolset: Annotated[str, Field(min_length=1)] | FileToolset = Field(
        description=(
            "The toolset: a component's name (in local/components/file-tools/toolset/) or path, "
            "or its settings written inline."
        )
    )
    tool: str = Field(min_length=1, description="The tool to call, e.g. read_file.")
    arguments: dict[str, JsonValue] | str = Field(
        default_factory=dict, description="The tool's arguments, as a model would send them: a mapping or JSON text."
    )

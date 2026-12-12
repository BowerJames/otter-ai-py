"""The package's input contract: the settings of a file toolset, the context its tools share.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from typing import Annotated

from pydantic import Field

from otter_core.config import AbsolutePath
from otter_tools.config import Toolset

__all__ = ["FileToolset"]

SKIP = (".git", ".venv", "node_modules", "__pycache__")


class FileToolset(Toolset):
    """Read-only file tools confined to one folder: the settings of the `file-tools:toolset`
    factory, and the context every file tool is bound to."""

    root: AbsolutePath = Field(
        description=(
            "The folder the tools may read, as an absolute path: paths a model gives are relative to "
            "it, and nothing outside it (even through a symlink) can be read."
        )
    )
    skip: list[Annotated[str, Field(min_length=1)]] = Field(
        default_factory=lambda: list(SKIP), description="Folder names that listing and searching never go into."
    )

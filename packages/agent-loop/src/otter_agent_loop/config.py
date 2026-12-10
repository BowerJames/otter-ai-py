"""The package's input contract: the limits a run works within.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from pydantic import Field

from otter_core.config import BaseConfig

__all__ = ["Limits"]


class Limits(BaseConfig):
    """What a run may use before it stops."""

    max_turns: int = Field(default=8, ge=1, description="Model turns before the run stops with reason max_turns.")
    tool_timeout: float | None = Field(
        default=60, gt=0, description="Seconds per tool call; a timeout is sent back to the model as an error."
    )
    max_parallel_tools: int = Field(
        default=4, ge=1, description="Tool calls of one turn run concurrently, up to this many at once."
    )

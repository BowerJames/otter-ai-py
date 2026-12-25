"""The package's input contract: the limits a call's tools work within."""

from pydantic import Field

from otter_core.config import BaseConfig

__all__ = ["Limits"]


class Limits(BaseConfig):
    """What a call's tools may use."""

    tool_timeout: float | None = Field(
        default=60, gt=0, description="Seconds per tool call; a timeout is sent back to the model as an error."
    )
    max_parallel_tools: int = Field(default=4, ge=1, description="Tool calls run concurrently, up to this many at once.")

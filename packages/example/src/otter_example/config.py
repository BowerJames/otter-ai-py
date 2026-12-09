"""The package's contract: the config models its commands accept.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from pydantic import Field

from otter_core.config import BaseConfig

__all__ = ["GreetConfig"]


class GreetConfig(BaseConfig):
    """Configuration for `otter example greet`."""

    name: str = Field(min_length=1, description="Who to greet.")
    times: int = Field(default=1, ge=1, le=10, description="How many greetings to produce.")

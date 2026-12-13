"""The package's output contract: what listeners receive.

Every event of every run, as agent-loop's run yields it, unchanged; and when a run raises, a
RunFailed instead of the loop's Done. So each run a listener sees ends with exactly one of the two.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from otter_agent_loop.events import LoopEvent

__all__ = ["AgentEvent", "RunFailed"]


class RunFailed(BaseModel):
    """A run raised: it stopped where it was, and the prompts queued behind it were dropped."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["error"] = "error"
    prompt: str = Field(description="The prompt whose run failed.")
    error_type: str = Field(description="The exception's class name.")
    message: str = Field(description="The exception's message.")
    cleared: list[str] = Field(description="Queued prompts that were dropped, in the order they were sent.")


AgentEvent = LoopEvent | RunFailed
"""Anything a listener receives."""

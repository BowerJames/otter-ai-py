"""The package's output contract: what listeners receive.

Every event of every run, as agent-loop's run yields it, unchanged; a Hook event for each
`before_run` the agent emits; a PromptBlocked when `before_run` blocks a prompt; and when a run
raises, a RunFailed instead of the loop's Done. So every prompt that leaves the queue ends with
exactly one of Done, PromptBlocked and RunFailed.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from otter_agent_loop.events import LoopEvent

__all__ = ["AgentEvent", "PromptBlocked", "RunFailed"]


class RunFailed(BaseModel):
    """A run raised: it stopped where it was, and the prompts queued behind it were dropped."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["error"] = "error"
    prompt: str = Field(description="The prompt whose run failed.")
    error_type: str = Field(description="The exception's class name.")
    message: str = Field(description="The exception's message.")
    cleared: list[str] = Field(description="Queued prompts that were dropped, in the order they were sent.")


class PromptBlocked(BaseModel):
    """A `before_run` handler blocked a prompt: it never ran, and the prompts queued behind it were
    dropped."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["blocked"] = "blocked"
    prompt: str = Field(description="The prompt that was blocked.")
    reason: str = Field(description="The handler's reason.")
    cleared: list[str] = Field(description="Queued prompts that were dropped, in the order they were sent.")


AgentEvent = LoopEvent | RunFailed | PromptBlocked
"""Anything a listener receives."""

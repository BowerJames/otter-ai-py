"""The package's output contract: what listeners receive.

For each prompt that leaves the queue, in order: a Hook event for `before_run`, if the agent has a
hook bus; then, unless the prompt was blocked, a UserMessageEvent as it enters the conversation,
which starts its run; then every event of the run, as agent-loop's run yields it, unchanged. It
ends with exactly one of the loop's Done, a PromptBlocked (`before_run` blocked it) or a RunFailed
(the run raised; it may come before the UserMessageEvent, if `before_run` itself failed).

The conversation, as the agent keeps it, is the `message` of each `user_message`,
`assistant_message` (unless its content is empty) and `tool_message` event, in order; the agent
leaves out a turn whose tool calls didn't all get a result, which happens only in a failed run.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from otter_agent_loop.events import LoopEvent
from otter_model_stream.config import UserMessage

__all__ = ["AgentEvent", "PromptBlocked", "RunFailed", "UserMessageEvent"]


class UserMessageEvent(BaseModel):
    """A prompt entered the conversation, and its run starts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["user_message"] = "user_message"
    message: UserMessage = Field(description="The user message added, after any `before_run` replacement.")
    prompt: str = Field(description="The text as it was sent to `prompt()`.")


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


AgentEvent = UserMessageEvent | LoopEvent | RunFailed | PromptBlocked
"""Anything a listener receives."""

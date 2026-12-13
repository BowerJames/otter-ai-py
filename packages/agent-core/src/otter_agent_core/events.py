"""The package's output contract: what listeners receive.

For each prompt that leaves the queue, in order: a Hook event for `before_run`, if the agent has a
hook bus; then, unless the prompt was blocked, a UserMessageEvent as it enters the conversation,
which starts its run; then every event of the run, as agent-loop's run yields it, unchanged. It
ends with exactly one of the loop's Done, a PromptBlocked (`before_run` blocked it) or a RunFailed
(the run raised; it may come before the UserMessageEvent, if `before_run` itself failed).

Queued prompts that will never run are reported in a PromptsDropped, straight after the event that
ended the run: `abort()` (after the aborted run's Done, or on its own if no run had started), a
failed run, or a blocked prompt. So every prompt sent either gets a UserMessageEvent, a
PromptBlocked, a RunFailed, or appears in a PromptsDropped.

The conversation, as the agent keeps it, is the `message` of each `user_message`,
`assistant_message` (unless it is None) and `tool_message` event, in order; the agent
leaves out a turn whose tool calls didn't all get a result, which happens only in a failed run.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from otter_agent_loop.events import LoopEvent
from otter_model_stream.conversation import UserMessage

__all__ = ["AgentCoreEvent", "PromptBlocked", "PromptsDropped", "RunFailed", "UserMessageEvent"]


class UserMessageEvent(BaseModel):
    """A prompt entered the conversation, and its run starts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["user_message"] = "user_message"
    message: UserMessage = Field(description="The user message added, after any `before_run` replacement.")
    prompt: str = Field(description="The text as it was sent to `prompt()`.")


class RunFailed(BaseModel):
    """A run raised: it stopped where it was. A PromptsDropped follows if prompts were queued."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["error"] = "error"
    prompt: str = Field(description="The prompt whose run failed.")
    error_type: str = Field(description="The exception's class name.")
    message: str = Field(description="The exception's message.")


class PromptBlocked(BaseModel):
    """A `before_run` handler blocked a prompt: it never ran. A PromptsDropped follows if prompts were
    queued."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["blocked"] = "blocked"
    prompt: str = Field(description="The prompt that was blocked.")
    reason: str = Field(description="The handler's reason.")


class PromptsDropped(BaseModel):
    """Queued prompts were dropped and will never run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["prompts_dropped"] = "prompts_dropped"
    reason: Literal["aborted", "failed", "blocked"] = Field(
        description="aborted: `abort()` was called; failed: the run before them raised; blocked: `before_run` "
        "blocked the prompt before them."
    )
    prompts: list[str] = Field(min_length=1, description="The prompts, as sent, in the order they were sent.")


AgentCoreEvent = UserMessageEvent | LoopEvent | RunFailed | PromptBlocked | PromptsDropped
"""Anything a listener receives."""

"""The package's output contract: what listeners receive.

For each prompt that leaves the queue, in order: a Hook event for `before_run`, if the agent has a
hook bus; then, unless the prompt was blocked, a UserMessageEvent as it enters the conversation,
which starts its run; then every event of the run, as agent-loop's run yields it, unchanged. It
ends with exactly one of the loop's Done, a PromptBlocked (`before_run` blocked it) or a RunFailed
(the run raised; it may come before the UserMessageEvent, if `before_run` itself failed).

A custom message (`add_custom_message`) waits in the same queue. When its turn comes it enters the
conversation without a run (its messages, already formatted by whoever added it, follow the
conversation as it is) and listeners get a CustomMessageEvent. An abort, a failed run or a blocked
prompt drops only the queued prompts: queued custom messages still go in.

Queued prompts that will never run are reported in a PromptsDropped, straight after the event that
ended the run: `abort()` (after the aborted run's Done, or on its own if no run had started), a
failed run, or a blocked prompt. So every prompt sent either gets a UserMessageEvent, a
PromptBlocked, a RunFailed, or appears in a PromptsDropped.

The conversation, as the agent keeps it, is the `message` of each `user_message`,
`assistant_message` (unless it is None) and `tool_message` event, in order, with each custom
message's messages where its `custom_message` event is (the event names the custom message, not
the messages it became); the agent leaves out a turn whose tool calls didn't all get a result,
which happens only in a failed run.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from otter_agent_loop.events import LoopEvent
from otter_model_stream.conversation import UserMessage

__all__ = [
    "AgentCoreEvent",
    "CustomMessageEvent",
    "ModelChanged",
    "PromptBlocked",
    "PromptsDropped",
    "RunFailed",
    "UserMessageEvent",
]


class UserMessageEvent(BaseModel):
    """A prompt entered the conversation, and its run starts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["user_message"] = "user_message"
    message: UserMessage = Field(description="The user message added, after any `before_run` replacement.")
    prompt: str = Field(description="The text as it was sent to `prompt()`.")


class CustomMessageEvent(BaseModel):
    """A custom message entered the conversation, without a run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["custom_message"] = "custom_message"
    id: str = Field(description="The custom message's id, as it was added.")
    custom_type: str = Field(description="Its type, as it was added.")
    content: str = Field(description="Its content, as it was added.")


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


class ModelChanged(BaseModel):
    """`set_model` replaced the model: runs that start from now on use the new one. A run in
    progress keeps the model it started with."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["model_changed"] = "model_changed"


AgentCoreEvent = (
    UserMessageEvent | CustomMessageEvent | LoopEvent | RunFailed | PromptBlocked | PromptsDropped | ModelChanged
)
"""Anything a listener receives."""

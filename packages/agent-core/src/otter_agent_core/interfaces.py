"""What the agent is given besides agent-loop's parts, and the hook point it emits.

Given a hook bus, the agent emits `before_run` when a queued prompt is about to run, before it
enters the conversation, with the payload `{"prompt": <text>, "queued": <prompts still waiting>}` (custom messages waiting
aren't counted).
A handler decides:

- null: run the prompt as it is;
- a ReplacePrompt, `{"prompt": <text>}`: run that text instead; it is what enters the conversation;
- a BlockPrompt, `{"block": true, "reason": <why>}`: don't run it. The prompt never enters the
  conversation, the queued prompts are dropped, and listeners get a PromptBlocked.

A decision of another shape, or a handler that raises, fails the run like an exception in it. The
same bus goes to agent-loop, for otter-tools' hook points (before_tool_call, tool_result).
"""

from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

__all__ = ["BEFORE_RUN", "BlockPrompt", "HookBus", "Listener", "ReplacePrompt"]

BEFORE_RUN = "before_run"
"""The hook emitted before a queued prompt runs; it may replace or block the prompt."""


class Listener(Protocol):
    """Receives every event the agent emits (an AgentCoreEvent from events.py), in order, as it happens."""

    async def __call__(self, event: BaseModel) -> None: ...


class HookBus(Protocol):
    """Where the agent emits its hook points: handlers' decision, or None for no change."""

    async def emit(self, hook: str, payload: dict[str, JsonValue]) -> dict[str, JsonValue] | None: ...


class ReplacePrompt(BaseModel):
    """A `before_run` decision: run `prompt` instead of the text that was sent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt: str = Field(description="The text to run, and to keep in the conversation.")


class BlockPrompt(BaseModel):
    """A `before_run` decision: `block: true` drops the prompt and the queue behind it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    block: bool = Field(description="Don't run the prompt.")
    reason: str | None = Field(default=None, min_length=1, description="Why; needed to block.")

    @model_validator(mode="after")
    def _reason_to_block(self) -> "BlockPrompt":
        if self.block and self.reason is None:
            raise ValueError("a decision that blocks needs a reason")
        return self

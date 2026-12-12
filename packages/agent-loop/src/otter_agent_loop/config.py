"""The package's input contract: the limits a run works within, and `otter agent-loop run`'s config.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from typing import Self

from pydantic import Field, model_validator

from otter_core.components import ComponentRef
from otter_core.config import BaseConfig
from otter_model_stream.config import Message, check_conversation

__all__ = ["Limits", "RunConfig"]


class Limits(BaseConfig):
    """What a run may use before it stops."""

    max_turns: int = Field(default=8, ge=1, description="Model turns before the run stops with reason max_turns.")
    tool_timeout: float | None = Field(
        default=60, gt=0, description="Seconds per tool call; a timeout is sent back to the model as an error."
    )
    max_parallel_tools: int = Field(
        default=4, ge=1, description="Tool calls of one turn run concurrently, up to this many at once."
    )


class RunConfig(BaseConfig):
    """Configuration for `otter agent-loop run`: a model and its tools, both components owned by
    other packages, and the conversation to continue until the model answers."""

    model: ComponentRef = Field(
        description=(
            "The model: `<package>:<name>` for a model component another package builds (e.g. "
            "model-catalog:glm-chat), or `{<package>: {settings}}` written inline."
        )
    )
    tools: list[ComponentRef] = Field(
        default_factory=list,
        description="Toolsets, each `<package>:<name>` (e.g. file-tools:repo) or `{<package>: {settings}}`.",
    )
    limits: Limits = Field(default_factory=Limits, description="What the run may use before it stops.")
    system_message: str | None = Field(default=None, min_length=1, description="Instructions for the model.")
    messages: list[Message] = Field(default_factory=list, description="The conversation so far, oldest first.")

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if not self.messages:
            raise ValueError("give the conversation to continue: at least one message")
        check_conversation(self.messages, [])
        return self

"""The package's output contract: what `otter scripted-model play` prints and records.

For each call: a CallStart, then the fixed stream's model-stream events, exactly as written.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from otter_model_stream.events import Finish, Message, ReasoningDelta, TextDelta, ToolCall, ToolCallDelta

__all__ = ["CallStart"]


class CallStart(BaseModel):
    """A call of the scripted stream begins; the fixed stream it plays follows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["call"] = "call"
    call: int = Field(ge=1, description="1 for the first call.")


PlayEvent = Annotated[
    CallStart | TextDelta | ReasoningDelta | ToolCallDelta | ToolCall | Message | Finish, Field(discriminator="type")
]
"""Anything `play` yields."""

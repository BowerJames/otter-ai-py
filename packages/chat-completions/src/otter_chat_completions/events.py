"""The package's output contract: the events `service.stream` yields.

A stream yields any number of TextDelta and ReasoningDelta events, then exactly one Finish.
Each event serializes to one line of JSON with `event.model_dump_json()`.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["Finish", "ReasoningDelta", "TextDelta", "Usage"]


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TextDelta(_Event):
    """The next piece of the answer text."""

    type: Literal["text"] = "text"
    text: str = Field(min_length=1)


class ReasoningDelta(_Event):
    """The next piece of the model's reasoning, for providers that stream it separately."""

    type: Literal["reasoning"] = "reasoning"
    text: str = Field(min_length=1)


class Usage(_Event):
    """Token counts reported by the API."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    reasoning_tokens: int | None = None


class Finish(_Event):
    """The end of the stream. Always the last event."""

    type: Literal["finish"] = "finish"
    reason: str | None = Field(description="Why generation stopped, e.g. stop or length; None if not reported.")
    usage: Usage | None = Field(default=None, description="Token usage, if the API reported it.")


StreamEvent = Annotated[TextDelta | ReasoningDelta | Finish, Field(discriminator="type")]

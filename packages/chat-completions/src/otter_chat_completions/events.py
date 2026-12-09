"""The package's output contract: the events `service.stream` yields.

A stream yields, in order of arrival, any number of TextDelta, ReasoningDelta and
ToolCallDelta events; then one ToolCall per complete tool call, in index order; then
exactly one Finish. Each event serializes to one line of JSON with `event.model_dump_json()`.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["Finish", "ReasoningDelta", "TextDelta", "ToolCall", "ToolCallDelta", "Usage"]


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


class ToolCallDelta(_Event):
    """A fragment of a tool call as it streams in. Fragments with the same index form one call.

    The first fragment of a call carries its id and name; later ones usually carry only more
    argument text. Providers that don't stream tool calls send each call as a single fragment.
    """

    type: Literal["tool_call_delta"] = "tool_call_delta"
    index: int = Field(ge=0, description="Which tool call in this turn the fragment belongs to.")
    id: str | None = Field(default=None, description="The call's id, if this fragment carries it.")
    name: str | None = Field(default=None, description="The function name, if this fragment carries it.")
    arguments: str = Field(default="", description="The next piece of the arguments' JSON text.")


class ToolCall(_Event):
    """A complete tool call, assembled from its fragments. Run it and send the result back."""

    type: Literal["tool_call"] = "tool_call"
    index: int = Field(ge=0, description="Position of the call in this turn.")
    id: str = Field(description="The call's id; send the result back with this tool_call_id.")
    name: str = Field(description="The function to call.")
    arguments: str = Field(description="The arguments exactly as the model produced them: JSON text, usually valid.")


class Usage(_Event):
    """Token counts reported by the API."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    reasoning_tokens: int | None = None


class Finish(_Event):
    """The end of the stream. Always the last event."""

    type: Literal["finish"] = "finish"
    reason: str | None = Field(
        description="Why generation stopped, e.g. stop, length or tool_calls; None if not reported."
    )
    usage: Usage | None = Field(default=None, description="Token usage, if the API reported it.")


StreamEvent = Annotated[
    TextDelta | ReasoningDelta | ToolCallDelta | ToolCall | Finish, Field(discriminator="type")
]

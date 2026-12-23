"""The package's input shapes: the conversation as input items, the tools and the request settings.

The conversation is the API's own list of input items, in order: messages, the model's reasoning
items, its function calls and their outputs. RequestSettings holds the arguments to
`client.responses.create(..., stream=True)` other than the conversation, the instructions and the
tools; anything else goes in `extra_body`. The package is stateless: every request sends the whole
conversation, with `store: false`, and asks for reasoning back encrypted so it can be sent again.
"""

from typing import Annotated, Literal

from pydantic import Discriminator, Field, JsonValue, Tag

from otter_core.config import BaseConfig

__all__ = [
    "FunctionCall",
    "FunctionCallOutput",
    "InputItem",
    "Message",
    "Reasoning",
    "ReasoningEffort",
    "ReasoningSummary",
    "RequestSettings",
    "Tool",
]

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
ReasoningSummary = Literal["auto", "concise", "detailed"]


# --- Input items ---------------------------------------------------------------------------


class Message(BaseConfig):
    """A message: the user's, or the model's text from an earlier turn."""

    type: Literal["message"] = "message"
    role: Literal["user", "assistant"]
    content: str = Field(description="The message text.")


class Reasoning(BaseConfig):
    """The model's reasoning from an earlier turn, sent back as the turn's `message` event gave it:
    the API needs its id and its encrypted content to carry the reasoning on."""

    type: Literal["reasoning"] = "reasoning"
    id: str = Field(min_length=1, description="The reasoning item's id, as the API gave it.")
    summary: list[str] = Field(default_factory=list, description="The summary's parts, as the API gave them.")
    encrypted_content: str | None = Field(default=None, description="The reasoning, encrypted by the API.")


class FunctionCall(BaseConfig):
    """A function call the model made in an earlier turn."""

    type: Literal["function_call"] = "function_call"
    call_id: str = Field(min_length=1, description="The call's id; its output refers to it.")
    name: str = Field(min_length=1, description="The function called.")
    arguments: dict[str, JsonValue] | str = Field(
        default_factory=dict,
        description="The arguments: a mapping, sent as JSON text; or JSON text as the model produced it, sent unchanged.",
    )


class FunctionCallOutput(BaseConfig):
    """The result of one function call, sent back to the model."""

    type: Literal["function_call_output"] = "function_call_output"
    call_id: str = Field(min_length=1, description="Id of the call this answers.")
    output: str = Field(description="The result, as text (often JSON).")


def _item_type(value: object) -> str | None:
    """An item's type; a message may leave it out, as the API allows."""
    if isinstance(value, dict):
        given = value.get("type")
        return str(given) if given is not None else ("message" if "role" in value else None)
    return getattr(value, "type", None)


InputItem = Annotated[
    Annotated[Message, Tag("message")]
    | Annotated[Reasoning, Tag("reasoning")]
    | Annotated[FunctionCall, Tag("function_call")]
    | Annotated[FunctionCallOutput, Tag("function_call_output")],
    Discriminator(_item_type),
]
"""One item of the conversation: told apart by `type`, which a message may leave out."""


# --- Tools ---------------------------------------------------------------------------------


class Tool(BaseConfig):
    """A function the model may call. Only function tools are supported."""

    type: Literal["function"] = "function"
    name: str = Field(min_length=1, description="The function's name, as the model will call it.")
    description: str | None = Field(default=None, description="What it does; the model uses it to decide when to call.")
    parameters: dict[str, JsonValue] | None = Field(
        default=None, description="JSON Schema for the arguments; omit if it takes none."
    )
    strict: bool | None = Field(
        default=None,
        description="Make arguments match the schema exactly. Unset is sent as false: the API's own default is true, "
        "which needs a schema written for it.",
    )


# --- Request -------------------------------------------------------------------------------


class RequestSettings(BaseConfig):
    """How to ask: every argument to `responses.create(...)` except the conversation, the
    instructions and the tools. Unset fields are not sent."""

    model: str = Field(min_length=1, description="The model's identifier.")
    reasoning_effort: ReasoningEffort | None = Field(
        default=None, description="How much the model should think; models support different subsets."
    )
    reasoning_summary: ReasoningSummary | None = Field(
        default=None, description="Ask for a summary of the reasoning, streamed as reasoning deltas."
    )
    max_output_tokens: int | None = Field(default=None, ge=1, description="Cap on generated tokens, reasoning included.")
    tool_choice: Literal["none", "auto", "required"] | None = Field(
        default=None, description="Whether the model may (auto), must (required) or must not (none) call tools."
    )
    parallel_tool_calls: bool | None = Field(
        default=None, description="Whether the model may make several tool calls in one turn."
    )
    temperature: float | None = Field(default=None, ge=0, le=2, description="Sampling temperature.")
    top_p: float | None = Field(default=None, ge=0, le=1, description="Nucleus sampling probability mass.")
    extra_body: dict[str, JsonValue] = Field(
        default_factory=dict, description="Other fields, merged into the request body as-is."
    )

"""The neutral events of a call: what every audio model yields, whatever its protocol.

There are no turns: both sides may speak at once, and not every model says when either starts or
stops. Audio is bytes here and base64 in JSON.
"""

import base64
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer

__all__ = [
    "Audio",
    "AudioEvent",
    "Closed",
    "Error",
    "Interrupted",
    "ModelTranscript",
    "ToolCall",
    "Usage",
    "UserTranscript",
]


class _Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Audio(_Event):
    """The model's voice, to be played after the audio before it. It may come faster than it plays."""

    type: Literal["audio"] = "audio"
    data: Annotated[bytes, PlainSerializer(lambda data: base64.b64encode(data).decode(), return_type=str, when_used="json")]


class _Transcript(_Event):
    text: str = Field(description="The next piece of the utterance: its pieces, joined as they are, are what was said.")
    utterance: int = Field(
        description="Which utterance it is part of. They are numbered in the order they belong in the conversation, "
        "which pieces needn't arrive in: the user's words can come after the answer to them has begun."
    )


class UserTranscript(_Transcript):
    """What the user said, as a transcriber heard it: the model may have understood it otherwise."""

    type: Literal["user_transcript"] = "user_transcript"


class ModelTranscript(_Transcript):
    """What the model says. It comes with the audio, so it can run ahead of what was heard."""

    type: Literal["model_transcript"] = "model_transcript"


class ToolCall(_Event):
    """The model calls a tool. Answer with `send_tool_result`; the conversation goes on meanwhile. Not
    every model can say what it wants: its arguments are then `{}`, and it is in the transcripts."""

    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: str = Field(description="JSON text exactly as the model produced it.")


class Interrupted(_Event):
    """Audio not played yet is no longer wanted. Drop it, and `report_played`. It comes whether or
    not any is left: the model can't know. A model that sends audio as it is to be played never sends
    it: it just stops."""

    type: Literal["interrupted"] = "interrupted"


class Error(_Event):
    """Something went wrong, and the call goes on."""

    type: Literal["error"] = "error"
    message: str


class Usage(BaseModel):
    """What the call used, in what its API counts: seconds, or tokens (each count includes the
    audio and cached ones named beside it). None is not counted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seconds: float | None = None
    input_tokens: int | None = None
    input_audio_tokens: int | None = None
    cached_tokens: int | None = None
    output_tokens: int | None = None
    output_audio_tokens: int | None = None


class Closed(_Event):
    """The call is over; always the last event. `reason` is requested (`aclose`), expired (it
    reached the API's limit) or ended (the API closed it for another reason)."""

    type: Literal["closed"] = "closed"
    reason: Literal["requested", "expired", "ended"]
    usage: Usage


type AudioEvent = Audio | UserTranscript | ModelTranscript | ToolCall | Interrupted | Error | Closed

"""The events a Live session yields: the standard's own server events, typed.

Each has the standard's name in `type` and its fields as the standard names them. Fields the
standard doesn't define are kept. A field the API may leave out is optional; one that is present but
breaks the standard fails validation, at that field. Audio is bytes here and base64 in JSON. Times
(`start_ms`, `end_ms`, `offset_ms`) are on the session's own timeline. `client_event_id` is the
client event an event answers; not every API gives it, except in errors.

`EVENTS` are the types known here, by name. The events of WebRTC, SIP and sideband connections
(`transport.*`, `session.paused`, video, reflected audio) and of decisions (`decision.*`) are not
among them.
"""

import base64
import binascii
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, BeforeValidator, ConfigDict, JsonValue, PlainSerializer

__all__ = [
    "EVENTS",
    "Audio",
    "CommentaryAppended",
    "ContextWindow",
    "Delegation",
    "DelegationCreated",
    "ErrorEvent",
    "Failure",
    "Info",
    "InputAudioMuted",
    "InputAudioUnmuted",
    "InputTranscriptDelta",
    "InstructionsAppended",
    "LiveEvent",
    "OutputAudioDelta",
    "OutputTranscriptDelta",
    "ResponseEvent",
    "SessionClosed",
    "SessionStarted",
    "SessionUpdated",
    "ThinkingAppended",
    "Usage",
    "UsageUpdated",
]


def _decoded(value: object) -> object:
    if not isinstance(value, str):
        return value
    try:
        return base64.b64decode(value, validate=True)
    except binascii.Error as exc:
        raise ValueError("not base64") from exc


Audio = Annotated[
    bytes,
    BeforeValidator(_decoded),
    PlainSerializer(lambda audio: base64.b64encode(audio).decode(), return_type=str, when_used="json"),
]
"""Raw audio in the session's format: bytes here, base64 in JSON."""


class _Read(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)


# --- What events carry ----------------------------------------------------------------------


class Failure(_Read):
    """What went wrong. `client_event_id` is the client event that caused it, if one did."""

    message: str | None = None
    type: str | None = None
    code: str | None = None
    param: str | None = None
    client_event_id: str | None = None


class Delegation(_Read):
    """Work the model handed over. `target` says to whom: client (the application), or responses (a
    backend model the API runs, whose response is `response_id`). It doesn't say what the work is."""

    id: str
    target: str
    response_id: str | None = None


class Usage(_Read):
    """The session's length so far, in seconds: a running total, not an amount to add up."""

    seconds: float
    active_seconds: float | None = None
    paused_seconds: float | None = None
    video_seconds: float | None = None


class ContextWindow(_Read):
    usage_ratio: float


# --- Events ---------------------------------------------------------------------------------


class _Event(_Read):
    event_id: str | None = None
    client_event_id: str | None = None


class ErrorEvent(_Event):
    """Something went wrong, most often with a client event; the session usually carries on."""

    type: Literal["error"]
    error: Failure


class Info(_Event):
    type: Literal["info"]
    code: str | None = None
    message: str | None = None


class SessionStarted(_Event):
    """The session's whole configuration, defaults included."""

    type: Literal["session.started"]
    session: dict[str, JsonValue]


class SessionUpdated(_Event):
    type: Literal["session.updated"]
    session: dict[str, JsonValue]


class SessionClosed(_Event):
    """The session's end and final usage. `reason` is close_requested, expired, content,
    remote_hangup or connection_lost."""

    type: Literal["session.closed"]
    reason: str
    usage: Usage | None = None
    session: dict[str, JsonValue] | None = None


class UsageUpdated(_Event):
    type: Literal["session.usage.updated"]
    usage: Usage
    context_window: ContextWindow | None = None


class InputAudioMuted(_Event):
    type: Literal["session.input_audio.muted"]


class InputAudioUnmuted(_Event):
    type: Literal["session.input_audio.unmuted"]


class OutputAudioDelta(_Event):
    """The model's voice. Nothing marks where an utterance ends. OpenAI sends it without a break, the
    silence included, and without times; an API that leaves silence out gives the times to place it
    by."""

    type: Literal["session.output_audio.delta"]
    delta: Audio
    start_ms: int | None = None
    end_ms: int | None = None


class _TimedEvent(_Event):
    start_ms: int
    end_ms: int


class InputTranscriptDelta(_TimedEvent):
    """What the user said. Nothing marks the end of a turn, and it can overlap the model's."""

    type: Literal["session.input_transcript.delta"]
    delta: str


class OutputTranscriptDelta(_TimedEvent):
    type: Literal["session.output_transcript.delta"]
    delta: str


class InstructionsAppended(_TimedEvent):
    type: Literal["session.instructions.appended"]


class ThinkingAppended(_TimedEvent):
    type: Literal["session.thinking.appended"]


class CommentaryAppended(_TimedEvent):
    """The model has been given the commentary. It may not have said it yet."""

    type: Literal["session.commentary.appended"]


class DelegationCreated(_Event):
    type: Literal["session.delegation.created"]
    delegation: Delegation
    offset_ms: int | None = None


class ResponseEvent(_Event):
    """An event of the backend's response, as the Responses standard writes it. The last one
    (`response.completed`) lists no output: take function calls from `response.output_item.done`."""

    type: Literal["response.event"]
    event: dict[str, JsonValue]
    delegation_id: str | None = None


type LiveEvent = (
    ErrorEvent
    | Info
    | SessionStarted
    | SessionUpdated
    | SessionClosed
    | UsageUpdated
    | InputAudioMuted
    | InputAudioUnmuted
    | OutputAudioDelta
    | InputTranscriptDelta
    | OutputTranscriptDelta
    | InstructionsAppended
    | ThinkingAppended
    | CommentaryAppended
    | DelegationCreated
    | ResponseEvent
)

EVENTS: dict[str, type[LiveEvent]] = {
    get_args(event.model_fields["type"].annotation)[0]: event for event in get_args(LiveEvent.__value__)
}
"""The event types known here, by the standard's name."""

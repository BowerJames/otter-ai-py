"""The events a Realtime session yields: the standard's own server events, typed.

Each has the standard's name in `type` and its fields as the standard names them. Fields the
standard doesn't define are kept. A field the API may leave out is optional; one that is present but
breaks the standard fails validation, at that field. Audio is bytes here and base64 in JSON.

`EVENTS` are the types known here, by name. The events of WebRTC and SIP (`output_audio_buffer.*`,
DTMF) and of the API's own MCP tools (`mcp_list_tools.*`, `response.mcp_call*`) are not among them.
"""

import base64
import binascii
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, BeforeValidator, ConfigDict, JsonValue, PlainSerializer

__all__ = [
    "EVENTS",
    "Audio",
    "ContentPart",
    "ContentPartAdded",
    "ContentPartDone",
    "ConversationCreated",
    "ErrorEvent",
    "Failure",
    "FunctionCallArgumentsDelta",
    "FunctionCallArgumentsDone",
    "InputAudioCleared",
    "InputAudioCommitted",
    "InputAudioTimeoutTriggered",
    "InputTranscriptionCompleted",
    "InputTranscriptionDelta",
    "InputTranscriptionFailed",
    "InputTranscriptionSegment",
    "Item",
    "ItemAdded",
    "ItemCreated",
    "ItemDeleted",
    "ItemDone",
    "ItemRetrieved",
    "ItemTruncated",
    "OutputAudioDelta",
    "OutputAudioDone",
    "OutputAudioTranscriptDelta",
    "OutputAudioTranscriptDone",
    "OutputItemAdded",
    "OutputItemDone",
    "OutputTextDelta",
    "OutputTextDone",
    "RateLimitsUpdated",
    "RealtimeEvent",
    "Response",
    "ResponseCreated",
    "ResponseDone",
    "SessionCreated",
    "SessionUpdated",
    "SpeechStarted",
    "SpeechStopped",
    "StatusDetails",
    "Usage",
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


class Item(_Read):
    """An item of the session's conversation: a message, a function call or a function's output.
    `call_id`, `name` and `arguments` (JSON, as the model wrote it) are a function call's."""

    type: str
    id: str | None = None
    status: str | None = None
    role: str | None = None
    content: list[dict[str, JsonValue]] | None = None
    call_id: str | None = None
    name: str | None = None
    arguments: str | None = None
    output: JsonValue = None


class ContentPart(_Read):
    type: str | None = None
    text: str | None = None
    transcript: str | None = None


class Failure(_Read):
    """What went wrong. `event_id` is the client event that caused it, if one did."""

    message: str | None = None
    type: str | None = None
    code: str | None = None
    param: str | None = None
    event_id: str | None = None


class StatusDetails(_Read):
    """Why a response ended as it did: a cancelled or incomplete one has a `reason`, a failed one an
    `error`."""

    type: str | None = None
    reason: str | None = None
    error: Failure | None = None


class _CachedDetails(_Read):
    text_tokens: int | None = None
    audio_tokens: int | None = None
    image_tokens: int | None = None


class _InputDetails(_CachedDetails):
    cached_tokens: int | None = None
    cached_tokens_details: _CachedDetails | None = None


class _OutputDetails(_Read):
    text_tokens: int | None = None
    audio_tokens: int | None = None


class Usage(_Read):
    """A response's tokens, by kind."""

    total_tokens: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    input_token_details: _InputDetails | None = None
    output_token_details: _OutputDetails | None = None


class Response(_Read):
    """A response. `status` is in_progress, completed, cancelled, incomplete or failed; `output` is
    its items, whole once it is done."""

    id: str
    status: str
    status_details: StatusDetails | None = None
    output: list[Item] = []
    usage: Usage | None = None


# --- Events ---------------------------------------------------------------------------------


class _Event(_Read):
    event_id: str | None = None


class ErrorEvent(_Event):
    """Something went wrong, most often with a client event; the session usually carries on."""

    type: Literal["error"]
    error: Failure


class SessionCreated(_Event):
    type: Literal["session.created"]
    session: dict[str, JsonValue]


class SessionUpdated(_Event):
    """The session's whole configuration, as it now is."""

    type: Literal["session.updated"]
    session: dict[str, JsonValue]


class ConversationCreated(_Event):
    type: Literal["conversation.created"]
    conversation: dict[str, JsonValue]


class _ItemEvent(_Event):
    item: Item
    previous_item_id: str | None = None


class ItemAdded(_ItemEvent):
    type: Literal["conversation.item.added"]


class ItemCreated(_ItemEvent):
    """The older name of `conversation.item.added`."""

    type: Literal["conversation.item.created"]


class ItemDone(_ItemEvent):
    type: Literal["conversation.item.done"]


class ItemRetrieved(_Event):
    type: Literal["conversation.item.retrieved"]
    item: Item


class ItemDeleted(_Event):
    type: Literal["conversation.item.deleted"]
    item_id: str


class ItemTruncated(_Event):
    """An assistant item's audio was cut at `audio_end_ms`, and its transcript removed."""

    type: Literal["conversation.item.truncated"]
    item_id: str
    content_index: int
    audio_end_ms: int


class _TranscriptionEvent(_Event):
    item_id: str
    content_index: int | None = None


class InputTranscriptionDelta(_TranscriptionEvent):
    type: Literal["conversation.item.input_audio_transcription.delta"]
    delta: str = ""


class InputTranscriptionCompleted(_TranscriptionEvent):
    """What the user said, as a separate model heard it. `usage` is that model's."""

    type: Literal["conversation.item.input_audio_transcription.completed"]
    transcript: str
    usage: dict[str, JsonValue] | None = None


class InputTranscriptionFailed(_TranscriptionEvent):
    type: Literal["conversation.item.input_audio_transcription.failed"]
    error: Failure


class InputTranscriptionSegment(_TranscriptionEvent):
    type: Literal["conversation.item.input_audio_transcription.segment"]
    id: str
    text: str
    speaker: str | None = None
    start: float
    end: float


class InputAudioCommitted(_Event):
    """The input audio became the user item `item_id`."""

    type: Literal["input_audio_buffer.committed"]
    item_id: str
    previous_item_id: str | None = None


class InputAudioCleared(_Event):
    type: Literal["input_audio_buffer.cleared"]


class SpeechStarted(_Event):
    type: Literal["input_audio_buffer.speech_started"]
    audio_start_ms: int
    item_id: str


class SpeechStopped(_Event):
    type: Literal["input_audio_buffer.speech_stopped"]
    audio_end_ms: int
    item_id: str


class InputAudioTimeoutTriggered(_Event):
    type: Literal["input_audio_buffer.timeout_triggered"]
    audio_start_ms: int
    audio_end_ms: int
    item_id: str


class ResponseCreated(_Event):
    type: Literal["response.created"]
    response: Response


class ResponseDone(_Event):
    """The response ended, however it ended: `response.status` says how."""

    type: Literal["response.done"]
    response: Response


class _OutputItemEvent(_Event):
    response_id: str
    output_index: int
    item: Item


class OutputItemAdded(_OutputItemEvent):
    type: Literal["response.output_item.added"]


class OutputItemDone(_OutputItemEvent):
    type: Literal["response.output_item.done"]


class _OutputEvent(_Event):
    response_id: str
    item_id: str
    output_index: int


class _ContentEvent(_OutputEvent):
    content_index: int


class ContentPartAdded(_ContentEvent):
    type: Literal["response.content_part.added"]
    part: ContentPart


class ContentPartDone(_ContentEvent):
    type: Literal["response.content_part.done"]
    part: ContentPart


class OutputTextDelta(_ContentEvent):
    type: Literal["response.output_text.delta"]
    delta: str


class OutputTextDone(_ContentEvent):
    type: Literal["response.output_text.done"]
    text: str


class OutputAudioDelta(_ContentEvent):
    type: Literal["response.output_audio.delta"]
    delta: Audio


class OutputAudioDone(_ContentEvent):
    """The last of the audio was sent; it may not have been played yet."""

    type: Literal["response.output_audio.done"]


class OutputAudioTranscriptDelta(_ContentEvent):
    type: Literal["response.output_audio_transcript.delta"]
    delta: str


class OutputAudioTranscriptDone(_ContentEvent):
    type: Literal["response.output_audio_transcript.done"]
    transcript: str


class FunctionCallArgumentsDelta(_OutputEvent):
    type: Literal["response.function_call_arguments.delta"]
    call_id: str
    delta: str


class FunctionCallArgumentsDone(_OutputEvent):
    type: Literal["response.function_call_arguments.done"]
    call_id: str
    name: str | None = None
    arguments: str


class RateLimitsUpdated(_Event):
    type: Literal["rate_limits.updated"]
    rate_limits: list[dict[str, JsonValue]]


type RealtimeEvent = (
    ErrorEvent
    | SessionCreated
    | SessionUpdated
    | ConversationCreated
    | ItemAdded
    | ItemCreated
    | ItemDone
    | ItemRetrieved
    | ItemDeleted
    | ItemTruncated
    | InputTranscriptionDelta
    | InputTranscriptionCompleted
    | InputTranscriptionFailed
    | InputTranscriptionSegment
    | InputAudioCommitted
    | InputAudioCleared
    | SpeechStarted
    | SpeechStopped
    | InputAudioTimeoutTriggered
    | ResponseCreated
    | ResponseDone
    | OutputItemAdded
    | OutputItemDone
    | ContentPartAdded
    | ContentPartDone
    | OutputTextDelta
    | OutputTextDone
    | OutputAudioDelta
    | OutputAudioDone
    | OutputAudioTranscriptDelta
    | OutputAudioTranscriptDone
    | FunctionCallArgumentsDelta
    | FunctionCallArgumentsDone
    | RateLimitsUpdated
)

EVENTS: dict[str, type[RealtimeEvent]] = {
    get_args(event.model_fields["type"].annotation)[0]: event for event in get_args(RealtimeEvent.__value__)
}
"""The event types known here, by the standard's name."""

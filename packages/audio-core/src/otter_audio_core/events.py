"""The package's output contract: what listeners receive, and the transcript.

Listeners get audio-stream's events as they come, but for the audio, which goes to the speaker, and
`interrupted`, which says here what came of it. Each `tool_call` is followed by that call's events,
as agent-loop gives them: its `before_tool_call` Hook (with a hook bus), a ToolStart unless the hook
blocked it, its `tool_result` Hook, and a ToolMessageEvent with the result the model gets. Calls run
at the same time as each other and as the talk, so their events are mixed with the rest. A call to a
tool still running when the call ends gets no ToolMessageEvent.

The last event is audio-stream's Closed, or a CallFailed.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from otter_agent_loop.events import Hook, ToolMessageEvent, ToolStart
from otter_audio_stream.events import Closed, Error, ModelTranscript, ToolCall, UserTranscript

__all__ = ["AudioCoreEvent", "CallFailed", "Interrupted", "Utterance"]


class Interrupted(BaseModel):
    """The user interrupted: the speaker was stopped, and the model told how much was heard. It also
    comes when everything had been played, and nothing was cut off."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["interrupted"] = "interrupted"
    played_ms: int = Field(description="How much of the audio since the last interruption, or the start, was played.")
    sent_ms: int = Field(description="How much of it there was.")
    cut_off: list[int] = Field(description="The utterances not played to their end.")


class CallFailed(BaseModel):
    """The call is over because something broke: most often, the connection was lost."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["failed"] = "failed"
    error_type: str = Field(description="The exception's class name.")
    message: str = Field(description="The exception's message.")


AudioCoreEvent = (
    UserTranscript | ModelTranscript | ToolCall | Hook | ToolStart | ToolMessageEvent | Interrupted | Error | Closed | CallFailed
)
"""Anything a listener receives."""


class Utterance(BaseModel):
    """Something one side said, as far as it has been transcribed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    number: int = Field(description="Its place in the conversation, as the transcript events number it.")
    role: Literal["user", "assistant"]
    text: str
    cut_off: bool = Field(
        default=False,
        description="It was interrupted before it was played to its end: `text` has words that weren't heard. "
        "Which ones, no API says.",
    )

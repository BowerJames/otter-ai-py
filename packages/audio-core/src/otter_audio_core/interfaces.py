"""What a call is given besides agent-loop's parts: a Speaker, and Listeners.

The model is audio-stream's AudioModel. The tool executor and hook bus are agent-loop's, with its
hook points: `before_tool_call` and `tool_result` hold the same and take the same decisions, so
what works for a text agent works here.
"""

from typing import Protocol

from pydantic import BaseModel

__all__ = ["Listener", "Speaker"]


class Speaker(Protocol):
    """Plays the model's voice: 16-bit mono PCM at audio-stream's SAMPLE_RATE. The call waits for
    both methods, so they return at once and the playing goes on by itself."""

    def play(self, data: bytes) -> None:
        """Play this after what was given before it. It may come faster than it plays."""
        ...

    def stop(self) -> int:
        """Drop what hasn't been played, and return how much was since the last `stop`, or the start:
        milliseconds of the audio given to `play`, gaps between it not counted."""
        ...


class Listener(Protocol):
    """Receives every event of the call (an AudioCoreEvent from events.py), in order."""

    async def __call__(self, event: BaseModel) -> None: ...

"""What an audio model is. Async and CLI-free.

An audio model is a line to something that listens, speaks and calls tools. A text `Model` answers
one request with one reply; a call is opened, goes on for a while, both sides speaking when they
like, and is closed.

    connection = await model.connect(system_message=..., tools=..., history=...)
    async with contextlib.aclosing(connection), contextlib.aclosing(connection.events()) as events:
        await connection.send_audio(chunk)         # from another task, without pause
        async for event in events:
            ...

audio-stream names no protocol. A protocol package (openai-realtime, openai-live) builds models that meet
`AudioModel`. What only one protocol can do isn't here: for that, use the protocol package itself.
"""

from collections.abc import AsyncGenerator, Sequence
from typing import Protocol as Interface

from otter_audio_stream.config import Said, Tool
from otter_audio_stream.events import AudioEvent

__all__ = ["AudioConnection", "AudioModel"]


class AudioConnection(Interface):
    """One call, until either side ends it. Audio is as config.py's SAMPLE_RATE says, both ways."""

    def events(self) -> AsyncGenerator[AudioEvent]:
        """What happens in the call, in order, each once, up to `Closed`; a lost connection raises
        instead. One reader at a time, and keep reading: a line nobody reads is dropped in time."""
        ...

    async def send_audio(self, data: bytes) -> None:
        """The next of the user's audio. Keep it coming at the pace of speech, silence included:
        that is how the model hears that the user has finished."""
        ...

    async def send_tool_result(self, call_id: str, output: str, *, is_error: bool = False) -> None:
        """Answer a tool call. The model goes on once every call it is waiting on is answered."""
        ...

    async def report_played(self, ms: int) -> None:
        """After `Interrupted`: how much was played of the audio since the one before it, or since
        the call began. The model then knows what the user heard. Do it at once: the model may
        already be answering."""
        ...

    async def aclose(self) -> None:
        """End the call. What came before it, and `Closed`, can still be read from `events()`."""
        ...


class AudioModel(Interface):
    """Opens calls, each separate. `aclose()` releases what the model itself holds."""

    async def connect(
        self, *, system_message: str | None, tools: Sequence[Tool] = (), history: Sequence[Said] = ()
    ) -> AudioConnection:
        """Open a call, ready for audio. None sends no system message, which leaves the API's own;
        `history` is what was said before, oldest first. What the API or the model can't take raises: not every model
        takes more than one tool."""
        ...

    async def aclose(self) -> None: ...

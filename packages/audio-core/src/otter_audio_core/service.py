"""One call with an audio model. Async and CLI-free.

    call = await audio_core(model, definitions, executor, speaker, system_message=..., listeners=[listener])
    await call.send_audio(chunk)     # from the microphone, without pause, silence included
    call.transcript()                # what each side has said so far
    await call.aclose()              # hang up

Building it opens the call, and it lasts until either side ends it: `aclose`, the API, or a lost
connection. Nothing reconnects: another call is another object, which can be given the
conversation so far as `history`.

- The model's voice goes to the speaker as it comes. When the user interrupts, the call stops the
  speaker, tells the model how much was heard, and marks what was cut off.
- Tools run in the background while both sides go on talking, each result going back as soon as it
  is there. They go to the executor as in agent-loop, with its timeout, its limit on how many run at
  once and its hook points. One that raises has a bug: unlike in a text run, that doesn't end the
  call. It is logged, and the model is told that the tool failed. So is a hook handler that raises
  or decides something that isn't a decision; the tool then hasn't run, or its result isn't sent.
- Listeners get every event but the audio, each in its own time: a slow one delays neither the
  voice nor the others. One that raises is logged and goes on with the next event.
- When the call ends, tools still running are cancelled. The last event is Closed, or CallFailed.

The model, tool executor, speaker and hook bus belong to whoever built them.
"""

import asyncio
import logging
from collections.abc import Sequence
from contextlib import aclosing
from typing import Annotated

from pydantic import Field

from otter_agent_loop.events import ToolMessageEvent
from otter_agent_loop.interfaces import HookBus, ToolCallBlock, ToolDefinition, ToolExecutor
from otter_agent_loop.service import ToolEvent, run_tool_call
from otter_audio_core.config import Limits
from otter_audio_core.events import AudioCoreEvent, CallFailed, Interrupted, Utterance
from otter_audio_core.interfaces import Listener, Speaker
from otter_audio_stream.config import BYTES_PER_MS, Said
from otter_audio_stream.events import Audio, AudioEvent, ModelTranscript, ToolCall, UserTranscript
from otter_audio_stream.events import Interrupted as ModelInterrupted
from otter_audio_stream.service import AudioConnection, AudioModel
from otter_core.errors import OtterError
from otter_model_stream.conversation import ToolMessage

__all__ = ["AudioCore", "AudioCoreError", "audio_core"]

logger = logging.getLogger(__name__)

TOOL_FAILED = "the tool failed"
"""What the model is told of a tool that raised; the log has the rest."""


class AudioCoreError(OtterError):
    """The call was given something it can't work with, or it is over."""


class _Subscription:
    """A listener and the events it has yet to receive."""

    def __init__(self, listener: Listener) -> None:
        self._listener = listener
        self._events: asyncio.Queue[AudioCoreEvent | None] = asyncio.Queue()
        self.task = asyncio.create_task(self._deliver())

    def give(self, event: AudioCoreEvent | None) -> None:
        """None is the end."""
        self._events.put_nowait(event)

    async def _deliver(self) -> None:
        while (event := await self._events.get()) is not None:
            try:
                await self._listener(event)
            except Exception:
                logger.exception("listener %r failed on a %s event", self._listener, event.type)


class AudioCore:
    """A call in progress. Built by audio_core, once its connection is open."""

    def __init__(
        self,
        connection: AudioConnection,
        tool_executor: ToolExecutor,
        speaker: Speaker,
        *,
        limits: Limits,
        hooks: HookBus | None,
        listeners: Sequence[Listener],
    ) -> None:
        self._connection = connection
        self._tool_executor = tool_executor
        self._speaker = speaker
        self._limits = limits
        self._hooks = hooks
        self._slots = asyncio.Semaphore(limits.max_parallel_tools)
        self._tools: set[asyncio.Task[None]] = set()
        self._utterances: dict[int, Utterance] = {}
        self._speaking: int | None = None
        """The model's latest utterance, which the audio that comes is taken to be part of."""
        self._sent: list[tuple[int | None, int]] = []
        """The audio since the last interruption: utterance and bytes."""
        self._hanging_up: asyncio.Task[None] | None = None
        self._over = asyncio.Event()
        self._subscriptions = [_Subscription(listener) for listener in listeners]
        self._reader = asyncio.create_task(self._read())

    async def send_audio(self, data: Annotated[bytes, Field(description="The next of the user's audio.")]) -> None:
        """Send the next of the user's audio. Keep it coming at the pace of speech, silence included."""
        if self._over.is_set():
            raise AudioCoreError("the call is over")
        await self._connection.send_audio(data)

    def transcript(self) -> list[Utterance]:
        """What has been said in this call, in the order it belongs in; the last may still be going
        on. The history the call was given isn't in it."""
        said = (self._utterances[number] for number in sorted(self._utterances))
        return [each.model_copy(update={"text": each.text.strip()}) for each in said if each.text.strip()]

    async def wait_closed(self) -> None:
        """Return once the call is over and every listener has had its last event."""
        await self._over.wait()
        # A listener may itself wait for the end: it can't wait for its own.
        if waiting := {each.task for each in self._subscriptions} - {asyncio.current_task()}:
            await asyncio.wait(waiting)

    async def aclose(self) -> None:
        """Hang up, and return once the call is over. Tools still running are cancelled."""
        await self._hang_up()
        await self.wait_closed()

    async def _hang_up(self) -> None:
        # In a task of its own: a tool may hang up, and is cancelled as the call ends.
        if self._hanging_up is None:
            self._hanging_up = asyncio.create_task(self._connection.aclose())
        await asyncio.shield(self._hanging_up)

    async def _read(self) -> None:
        last: AudioCoreEvent | None = None
        try:
            async with aclosing(self._connection.events()) as events:
                async for event in events:
                    if (seen := await self._take(event)) is None:
                        continue
                    if seen.type == "closed":
                        last = seen
                        break
                    self._emit(seen)
            if last is None:
                raise AudioCoreError("the model's events ended without a closed event")
        except Exception as exc:
            if isinstance(exc, OtterError):
                logger.warning("the call failed: %s", exc)
            else:
                logger.exception("the call failed")
            last = CallFailed(error_type=type(exc).__name__, message=str(exc))
        await self._end(last)

    async def _end(self, last: AudioCoreEvent) -> None:
        running = list(self._tools)
        for task in running:
            logger.info("the call is over: cancelled %s", task.get_name())
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        try:
            await self._hang_up()
        except Exception:
            logger.exception("the connection didn't close")
        self._over.set()
        self._emit(last)
        for subscription in self._subscriptions:
            subscription.give(None)

    async def _take(self, event: AudioEvent) -> AudioCoreEvent | None:
        """Act on what the model sent, and give what listeners are told of it."""
        match event:
            case Audio():
                self._speaker.play(event.data)
                self._sent.append((self._speaking, len(event.data)))
                return None
            case ModelInterrupted():
                return await self._interrupted()
            case UserTranscript():
                self._add(event.utterance, "user", event.text)
            case ModelTranscript():
                self._speaking = event.utterance
                self._add(event.utterance, "assistant", event.text)
            case ToolCall():
                self._emit(event)  # before any of the call's own events
                self._start(event)
                return None
        return event

    def _add(self, number: int, role: str, text: str) -> None:
        before = self._utterances.get(number)
        if before is None:
            self._utterances[number] = Utterance.model_validate({"number": number, "role": role, "text": text})
        else:
            self._utterances[number] = before.model_copy(update={"text": before.text + text})

    async def _interrupted(self) -> Interrupted:
        sent, self._sent = self._sent, []
        played = self._speaker.stop()
        await self._connection.report_played(played)
        cut_off: set[int] = set()
        position = 0
        for utterance, size in sent:
            position += size
            if utterance is not None and position // BYTES_PER_MS > played:
                cut_off.add(utterance)
        for number in cut_off:
            self._utterances[number] = self._utterances[number].model_copy(update={"cut_off": True})
        return Interrupted(played_ms=played, sent_ms=position // BYTES_PER_MS, cut_off=sorted(cut_off))

    # Tools

    def _start(self, call: ToolCall) -> None:
        task = asyncio.create_task(self._run_tool(call), name=f"{call.name} ({call.id})")
        self._tools.add(task)
        task.add_done_callback(self._tools.discard)

    async def _run_tool(self, call: ToolCall) -> None:
        results: list[ToolMessage] = []

        def emit(event: ToolEvent) -> None:
            if isinstance(event, ToolMessageEvent):
                results.append(event.message)
            self._emit(event)

        try:
            await run_tool_call(
                ToolCallBlock(type="tool_call", id=call.id, name=call.name, arguments=call.arguments),
                self._tool_executor,
                tool_timeout=self._limits.tool_timeout,
                hooks=self._hooks,
                slots=self._slots,
                emit=emit,
            )
        except Exception:
            logger.exception("the tool call %s (%s) failed", call.name, call.id)
            message = ToolMessage(role="tool", tool_call_id=call.id, content=TOOL_FAILED, is_error=True)
            emit(ToolMessageEvent(message=message, name=call.name, duration=0))
        try:
            await self._connection.send_tool_result(call.id, results[0].content, is_error=bool(results[0].is_error))
        except OtterError as exc:  # the connection went first: whoever reads it says so
            logger.warning("the result of %s (%s) wasn't sent: %s", call.name, call.id, exc)

    def _emit(self, event: AudioCoreEvent) -> None:
        for subscription in self._subscriptions:
            subscription.give(event)


def _check(tool_executor: object, speaker: object, hooks: object, listeners: Sequence[object]) -> None:
    if not callable(tool_executor):
        raise AudioCoreError(f"the tool executor must be callable, not {type(tool_executor).__name__}")
    if not all(callable(getattr(speaker, name, None)) for name in ("play", "stop")):
        raise AudioCoreError(f"the speaker must have play and stop methods, which {type(speaker).__name__} doesn't")
    if hooks is not None and not callable(getattr(hooks, "emit", None)):
        raise AudioCoreError(f"the hooks must be a hook bus with an emit method, not {type(hooks).__name__}")
    for listener in listeners:
        if not callable(listener):
            raise AudioCoreError(f"a listener must be callable, not {type(listener).__name__}")


async def audio_core(
    model: Annotated[AudioModel, Field(description="An audio model component: anything that opens calls.")],
    tool_definitions: Annotated[list[ToolDefinition], Field(description="The tools the model is offered; may be empty.")],
    tool_executor: Annotated[
        ToolExecutor, Field(description="A tool executor component: runs every tool call the model makes, whatever its name.")
    ],
    speaker: Annotated[Speaker, Field(description="A speaker component: plays the model's voice.")],
    system_message: Annotated[
        str | None, Field(description="Instructions for the model, sent as given, even empty; None sends none.")
    ] = None,
    history: Annotated[
        list[Said], Field(description="What was said before this call, oldest first; empty by default.")
    ] = [],  # noqa: B006  # validated into a fresh list for each component
    limits: Annotated[Limits, Field(description="What the call's tools may use.")] = Limits(),
    hooks: Annotated[
        HookBus | None, Field(description="A hook bus component, for before_tool_call and tool_result.")
    ] = None,
    listeners: Annotated[
        list[Listener], Field(description="Listener components: each receives every event but the audio.")
    ] = [],  # noqa: B006  # validated into a fresh list for each component
) -> AudioCore:
    """Open a call with an audio model, and run it until it ends."""
    if not callable(getattr(model, "connect", None)):
        raise AudioCoreError(f"the model must be an audio model with a connect method, not {type(model).__name__}")
    _check(tool_executor, speaker, hooks, listeners)
    connection = await model.connect(system_message=system_message, tools=tool_definitions, history=history)
    return AudioCore(connection, tool_executor, speaker, limits=limits, hooks=hooks, listeners=listeners)

"""One call, on a connection the test plays itself. Never the network."""

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import aclosing, asynccontextmanager
from typing import Any

import pytest
from pydantic import BaseModel, JsonValue

from otter_agent_loop.interfaces import HookBus, ToolCallBlock, ToolExecutor, ToolOutput
from otter_audio_core import audio_core
from otter_audio_core.config import Limits
from otter_audio_core.interfaces import Listener
from otter_audio_core.service import AudioCore, AudioCoreError
from otter_audio_stream.config import BYTES_PER_MS, Said, Tool
from otter_audio_stream.events import Audio, AudioEvent, Closed, Error, Interrupted, ModelTranscript, ToolCall, Usage, UserTranscript
from otter_audio_stream.service import AudioConnection
from otter_core.errors import OtterError

CALL = ToolCall(id="c1", name="look", arguments='{"a": 1}')


class Line:
    """A connection: the test gives what the model sends, and reads what it was sent."""

    def __init__(self) -> None:
        self.sent: list[tuple[object, ...]] = []
        self._events: asyncio.Queue[AudioEvent | Exception] = asyncio.Queue()

    def give(self, *events: AudioEvent | Exception) -> None:
        for event in events:
            self._events.put_nowait(event)

    async def events(self) -> AsyncGenerator[AudioEvent]:
        while True:
            event = await self._events.get()
            if isinstance(event, Exception):
                raise event
            yield event
            if isinstance(event, Closed):
                return

    async def send_audio(self, data: bytes) -> None:
        self.sent.append(("audio", data))

    async def send_tool_result(self, call_id: str, output: str, *, is_error: bool = False) -> None:
        self.sent.append(("result", call_id, output, is_error))

    async def report_played(self, ms: int) -> None:
        self.sent.append(("played", ms))

    async def aclose(self) -> None:
        self.sent.append(("close",))
        self.give(Closed(reason="requested", usage=Usage()))


class Model:
    def __init__(self, line: Line) -> None:
        self.line = line
        self.given: dict[str, object] = {}

    async def connect(
        self, *, system_message: str | None, tools: Sequence[Tool] = (), history: Sequence[Said] = ()
    ) -> AudioConnection:
        self.given = {"system_message": system_message, "tools": list(tools), "history": list(history)}
        return self.line

    async def aclose(self) -> None: ...


class Speaker:
    def __init__(self) -> None:
        self.played = 0
        self.heard: list[bytes] = []

    def play(self, data: bytes) -> None:
        self.heard.append(data)

    def stop(self) -> int:
        return self.played


class Log:
    """A listener that keeps what it hears."""

    def __init__(self) -> None:
        self.events: list[Any] = []

    async def __call__(self, event: BaseModel) -> None:
        self.events.append(event)

    @property
    def types(self) -> list[str]:
        return [event.type for event in self.events]


async def looks(call: ToolCallBlock) -> ToolOutput:
    return ToolOutput(output=f"{call.name} {call.arguments}")


class Test:
    __test__ = False

    def __init__(self, call: AudioCore, line: Line, speaker: Speaker, log: Log) -> None:
        self.call, self.line, self.speaker, self.log = call, line, speaker, log


@asynccontextmanager
async def calling(
    executor: ToolExecutor = looks, *, limits: Limits = Limits(), hooks: HookBus | None = None, listeners: Sequence[Listener] = ()
) -> AsyncIterator[Test]:
    line, speaker, log = Line(), Speaker(), Log()
    call = await audio_core(Model(line), [], executor, speaker, limits=limits, hooks=hooks, listeners=[*listeners, log])
    async with asyncio.timeout(5), aclosing(call):
        yield Test(call, line, speaker, log)


async def settle() -> None:
    """Let everything that can happen now, happen."""
    for _ in range(30):
        await asyncio.sleep(0)


def audio(ms: int) -> Audio:
    return Audio(data=bytes(ms * BYTES_PER_MS))


# --- The talk -------------------------------------------------------------------------------


async def test_the_model_is_called_with_what_was_given() -> None:
    model = Model(Line())
    tools, history = [Tool(name="look")], [Said(role="user", text="Hi")]
    call = await audio_core(model, tools, looks, Speaker(), system_message="Be brief.", history=history)
    await call.aclose()
    assert model.given == {"system_message": "Be brief.", "tools": tools, "history": history}


async def test_the_voice_goes_to_the_speaker_and_the_rest_to_listeners() -> None:
    async with calling() as it:
        await it.call.send_audio(b"\x01\x02")
        said, wrong = UserTranscript(text="Hi", utterance=1), Error(message="Oh")
        it.line.give(said, audio(1), wrong)
        await settle()
        assert it.log.events == [said, wrong]
        assert it.speaker.heard == [bytes(BYTES_PER_MS)]
        assert it.line.sent == [("audio", b"\x01\x02")]


async def test_the_transcript_is_in_the_order_it_belongs_in() -> None:
    async with calling() as it:
        it.line.give(
            UserTranscript(text=" What", utterance=1),
            ModelTranscript(text=" Yel", utterance=2),
            UserTranscript(text=" colour?", utterance=1),
            ModelTranscript(text="low.", utterance=2),
            UserTranscript(text=" ", utterance=3),
        )
        await settle()
        assert [(each.number, each.role, each.text) for each in it.call.transcript()] == [
            (1, "user", "What colour?"),
            (2, "assistant", "Yellow."),
        ]


@pytest.mark.parametrize(("played", "cut_off"), [(0, [2, 4]), (150, [2, 4]), (300, [4]), (500, []), (900, [])])
async def test_an_interruption_stops_the_speaker_and_marks_what_was_cut_off(played: int, cut_off: list[int]) -> None:
    async with calling() as it:
        it.speaker.played = played
        it.line.give(ModelTranscript(text="a", utterance=2), audio(100), audio(200), ModelTranscript(text="b", utterance=4), audio(200))
        it.line.give(Interrupted(), ModelTranscript(text="c", utterance=6), audio(50))
        await settle()
        event = it.log.events[2]
        assert (event.type, event.played_ms, event.sent_ms, event.cut_off) == ("interrupted", played, 500, cut_off)
        assert it.line.sent == [("played", played)]
        assert [each.number for each in it.call.transcript() if each.cut_off] == cut_off
        it.speaker.played = 50
        it.line.give(Interrupted())
        await settle()
        assert (it.log.events[-1].sent_ms, it.log.events[-1].cut_off) == (50, [])


# --- Tools ----------------------------------------------------------------------------------


async def test_a_tool_runs_while_the_talk_goes_on() -> None:
    done = asyncio.Event()

    async def slow(call: ToolCallBlock) -> ToolOutput:
        await done.wait()
        return ToolOutput(output="Friday", is_error=True)

    async with calling(slow) as it:
        it.line.give(CALL, ModelTranscript(text="Wait", utterance=1))
        await settle()
        assert it.log.types == ["tool_call", "model_transcript", "tool_start"] and it.line.sent == []
        done.set()
        await settle()
        assert it.log.types[3:] == ["tool_message"]
        assert it.line.sent == [("result", "c1", "Friday", True)]


async def test_a_tool_gets_the_call_as_the_model_made_it() -> None:
    async with calling() as it:
        it.line.give(CALL)
        await settle()
        assert it.line.sent == [("result", "c1", 'look {"a": 1}', False)]


async def test_only_so_many_tools_run_at_once() -> None:
    running: list[str] = []

    async def stays(call: ToolCallBlock) -> ToolOutput:
        running.append(call.id)
        await asyncio.Event().wait()
        raise AssertionError

    async with calling(stays, limits=Limits(max_parallel_tools=2)) as it:
        it.line.give(*(ToolCall(id=f"c{number}", name="look", arguments="{}") for number in range(3)))
        await settle()
        assert running == ["c0", "c1"]


async def test_a_tool_that_raises_doesnt_end_the_call(caplog: pytest.LogCaptureFixture) -> None:
    async def breaks(call: ToolCallBlock) -> ToolOutput:
        raise RuntimeError("secret detail")

    async with calling(breaks) as it:
        it.line.give(CALL)
        await settle()
        it.line.give(UserTranscript(text="Still here?", utterance=1))
        await settle()
        assert it.log.types == ["tool_call", "tool_start", "tool_message", "user_transcript"]
        assert it.line.sent == [("result", "c1", "the tool failed", True)]
    assert "secret detail" in caplog.text


async def test_a_tool_that_takes_too_long_is_an_error_to_the_model() -> None:
    async def hangs(call: ToolCallBlock) -> ToolOutput:
        await asyncio.Event().wait()
        raise AssertionError

    async with calling(hangs, limits=Limits(tool_timeout=0.01)) as it:
        it.line.give(CALL)
        await asyncio.sleep(0.05)
        assert it.line.sent == [("result", "c1", "the tool timed out after 0.01 seconds", True)]


class Hooks:
    def __init__(self, decisions: dict[str, dict[str, JsonValue]]) -> None:
        self._decisions = decisions

    async def emit(self, hook: str, payload: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
        return self._decisions.get(hook)


@pytest.mark.parametrize(
    ("decisions", "result", "types"),
    [
        ({"before_tool_call": {"block": True, "reason": "No."}}, ("No.", True), ["hook"]),
        ({"tool_result": {"output": "Other"}}, ("Other", False), ["hook", "tool_start", "hook"]),
        # A handler's bug: the tool doesn't run unapproved.
        ({"before_tool_call": {"blokc": True}}, ("the tool failed", True), ["hook"]),
    ],
)
async def test_hooks_decide_as_in_the_loop(
    decisions: dict[str, dict[str, JsonValue]], result: tuple[str, bool], types: list[str]
) -> None:
    async with calling(hooks=Hooks(decisions)) as it:
        it.line.give(CALL)
        await settle()
        assert it.line.sent == [("result", "c1", *result)]
        assert it.log.types == ["tool_call", *types, "tool_message"]


# --- Listeners ------------------------------------------------------------------------------


async def test_a_listener_that_is_slow_or_raises_holds_nothing_up(caplog: pytest.LogCaptureFixture) -> None:
    heard: list[str] = []

    async def stuck(event: BaseModel) -> None:
        await asyncio.sleep(0.05)
        heard.append("event")

    async def raises(event: BaseModel) -> None:
        raise RuntimeError("a listener's bug")

    async with calling(listeners=[stuck, raises]) as it:
        it.line.give(UserTranscript(text="a", utterance=1), audio(1), UserTranscript(text="b", utterance=1))
        await settle()
        assert it.log.types == ["user_transcript"] * 2 and len(it.speaker.heard) == 1 and heard == []
        await it.call.aclose()
        assert heard == ["event"] * 3  # the end waits for it
    assert [record.message.endswith("event") for record in caplog.records if "raises" in record.message] == [True] * 3


# --- The end --------------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["requested", "ended", "lost", "speaker"])
async def test_the_end_cancels_tools_closes_the_connection_and_comes_last(how: str) -> None:
    cancelled: list[str] = []

    async def stays(call: ToolCallBlock) -> ToolOutput:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(call.id)
            raise
        raise AssertionError

    async with calling(stays) as it:
        it.line.give(CALL)
        await settle()
        if how == "requested":
            await it.call.aclose()
        elif how == "ended":
            it.line.give(Closed(reason="ended", usage=Usage()))
        elif how == "lost":
            it.line.give(OtterError("gone"))
        else:
            it.speaker.heard = None  # type: ignore[assignment]  # a speaker with a bug
            it.line.give(audio(1))
        await it.call.wait_closed()
        assert cancelled == ["c1"]
        assert it.line.sent == [("close",)]
        assert it.log.types == ["tool_call", "tool_start", "closed" if how in ("requested", "ended") else "failed"]
        with pytest.raises(AudioCoreError, match="the call is over"):
            await it.call.send_audio(b"")
        await it.call.aclose()
        assert it.line.sent == [("close",)]


async def test_a_tool_may_hang_up() -> None:
    calls: list[AudioCore] = []

    async def hangs_up(call: ToolCallBlock) -> ToolOutput:
        await calls[0].aclose()
        raise AssertionError

    async with calling(hangs_up) as it:
        calls.append(it.call)
        it.line.give(CALL)
        await it.call.wait_closed()
        assert it.log.types == ["tool_call", "tool_start", "closed"]


async def test_a_listener_may_hang_up() -> None:
    calls: list[AudioCore] = []

    async def hangs_up(event: BaseModel) -> None:
        await calls[0].aclose()

    async with calling(listeners=[hangs_up]) as it:
        calls.append(it.call)
        it.line.give(Error(message="Oh"))
        await it.call.wait_closed()
        assert it.log.types == ["error", "closed"]


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        ({"model": object()}, "must be an audio model"),
        ({"tool_executor": 1}, "tool executor must be callable"),
        ({"speaker": object()}, "must have play and stop"),
        ({"hooks": object()}, "must be a hook bus"),
        ({"listeners": [1]}, "a listener must be callable"),
    ],
)
async def test_what_it_cant_work_with_is_refused_before_calling(wrong: dict[str, Any], message: str) -> None:
    model = Model(Line())
    given: dict[str, Any] = {"model": model, "tool_definitions": [], "tool_executor": looks, "speaker": Speaker(), **wrong}
    with pytest.raises(AudioCoreError, match=message):
        await audio_core(**given)
    assert model.given == {}

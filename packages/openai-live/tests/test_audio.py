"""An openai-live model as audio-stream's `AudioModel`, against a WebSocket server on this machine,
which answers as each test says. Never the network."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from typing import Any

import pytest
from pydantic import SecretStr
from websockets.asyncio.server import ServerConnection, serve

from otter_audio_stream.config import Said, Tool
from otter_audio_stream.events import Audio, AudioEvent, Closed, Error, ModelTranscript, ToolCall, UserTranscript
from otter_audio_stream.service import AudioConnection, AudioModel
from otter_openai_live import openai_live_audio_model
from otter_openai_live.config import JsonObject
from otter_openai_live.service import OpenAILiveError

DELEGATE = Tool(name="delegate", description="Looks things up.")
WORK: JsonObject = {"type": "session.delegation.created", "delegation": {"id": "d1", "type": "delegation", "target": "client"}}


def heard(text: str, start: int, end: int) -> JsonObject:
    return {"type": "session.input_transcript.delta", "delta": text, "start_ms": start, "end_ms": end}


def said(text: str, start: int, end: int) -> JsonObject:
    return {"type": "session.output_transcript.delta", "delta": text, "start_ms": start, "end_ms": end}


@asynccontextmanager
async def api(
    *events: object, reason: str | None = "close_requested", hang_up: bool = False
) -> AsyncIterator[tuple[AudioModel, list[dict[str, Any]]]]:
    """A model whose API sends these once a session has started, and what it has been sent. It
    closes with `reason` when asked, or by itself (`hang_up`); None closes without a word."""
    received: list[dict[str, Any]] = []

    async def handle(socket: ServerConnection) -> None:
        async for data in socket:
            event = json.loads(data)
            received.append({key: value for key, value in event.items() if key != "event_id"})
            if event["type"] == "session.start":
                for answer in ({"type": "session.started", "session": {}}, *events):
                    await socket.send(json.dumps(answer))
            if event["type"] == "session.close" or hang_up:
                if reason is not None:
                    await socket.send(json.dumps({"type": "session.closed", "reason": reason, "usage": {"seconds": 12}}))
                return

    async with serve(handle, "127.0.0.1", 0, logger=logging.getLogger("test.server")) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        url: Any = f"http://127.0.0.1:{port}/v1"
        model: AudioModel = openai_live_audio_model(url, SecretStr("test-key"), {"model": "m"})
        async with aclosing(model):
            yield model, received


async def read(connection: AudioConnection, count: int | None = None) -> list[AudioEvent]:
    """The next `count` events, or all up to the end."""
    found: list[AudioEvent] = []
    async with asyncio.timeout(5), aclosing(connection.events()) as events:
        async for event in events:
            found.append(event)
            if len(found) == count:
                break
    return found


async def everything(connection: AudioConnection) -> list[AudioEvent]:
    """Hang up, and give all that came but `Closed`."""
    await connection.aclose()
    events = await read(connection)
    assert isinstance(events[-1], Closed)
    return events[:-1]


# --- Connecting -----------------------------------------------------------------------------


async def test_a_call_starts_with_its_message_and_history() -> None:
    async with api() as (model, received):
        history = [Said(role="user", text="Hi"), Said(role="assistant", text="Hello")]
        await everything(await model.connect(system_message="Be brief.", history=history))
    assert received[0]["session"] == {
        "model": "m",
        "audio": {"format": {"type": "audio/pcm", "rate": 24000}},
        "delegation": {"type": "client"},
        "instructions": "Be brief.",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Hello"}]},
        ],
    }


async def test_nothing_given_is_left_to_the_api() -> None:
    async with api() as (model, received):
        await everything(await model.connect(system_message=None))
    assert set(received[0]["session"]) == {"model", "audio", "delegation"}


async def test_the_model_is_told_of_its_tool_and_the_log_says_so(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, "otter_openai_live")
    async with api() as (model, received):
        await everything(await model.connect(system_message="Be brief.", tools=[DELEGATE]))
    message, _, added = received[0]["session"]["instructions"].partition("\n\n")
    assert message == "Be brief."
    assert "delegate" in added and "Looks things up." in added
    assert added in caplog.text


async def test_a_second_tool_is_refused() -> None:
    async with api() as (model, received):
        with pytest.raises(OpenAILiveError, match="takes one: got delegate, book"):
            await model.connect(system_message=None, tools=[DELEGATE, Tool(name="book")])
    assert received == []


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"instructions": "a", "input": []}, "can't set instructions, input"),
        ({"audio": {"format": {}}}, r"can't set audio\.format"),
        ({"delegation": {"type": "responses"}}, "handed to the client"),
    ],
)
def test_settings_a_call_cant_use_are_refused(settings: JsonObject, message: str) -> None:
    url: Any = "http://127.0.0.1:1/v1"
    with pytest.raises(OpenAILiveError, match=message):
        openai_live_audio_model(url, SecretStr("test-key"), {"model": "m", **settings})


# --- Audio and transcripts ------------------------------------------------------------------


async def test_audio_goes_both_ways_as_it_is() -> None:
    async with api({"type": "session.output_audio.delta", "delta": "Af8="}) as (model, received):
        connection = await model.connect(system_message=None)
        await connection.send_audio(b"\x02\xfe")
        await connection.report_played(100)
        assert await everything(connection) == [Audio(data=b"\x01\xff")]
    assert received[1:] == [{"type": "session.input_audio.append", "audio": "Av4="}, {"type": "session.close"}]


@pytest.mark.parametrize(
    ("pieces", "utterances"),
    [
        # A question and its answer, then another.
        ([heard("a", 0, 400), said("b", 900, 1100), heard("c", 2000, 2200), said("d", 2700, 2800)], [1, 2, 3, 4]),
        # The same side goes on, and then after a pause.
        ([said("a", 0, 400), said("b", 1900, 2000), said("c", 3501, 3600)], [1, 1, 2]),
        # As OpenAI sent it: the user's last words come once the answer has begun.
        (
            [
                heard(" a", 1800, 2000),
                heard(" ripe", 2200, 2400),
                said(" A ripe", 2600, 2800),
                heard(" banana", 2800, 3000),
                said(" banana", 2800, 3000),
                heard("?", 3000, 3200),
                said(" is", 3200, 3400),
            ],
            [1, 1, 2, 1, 2, 1, 2],
        ),
    ],
)
async def test_utterances_are_told_apart_by_the_speakers_own_pauses(pieces: list[JsonObject], utterances: list[int]) -> None:
    async with api(*pieces) as (model, _):
        events = await everything(await model.connect(system_message=None))
    assert [event.utterance for event in events if isinstance(event, UserTranscript | ModelTranscript)] == utterances


# --- Work -----------------------------------------------------------------------------------


@pytest.mark.parametrize(("is_error", "content"), [(False, "Friday"), (True, "Error: Friday")])
async def test_work_handed_over_is_a_call_to_the_tool(is_error: bool, content: str) -> None:
    async with api(WORK) as (model, received):
        connection = await model.connect(system_message=None, tools=[DELEGATE])
        assert await read(connection, 1) == [ToolCall(id="d1", name="delegate", arguments="{}")]
        await connection.send_tool_result("d1", "Friday", is_error=is_error)
        with pytest.raises(OpenAILiveError, match="no tool call 'd1' is waiting"):
            await connection.send_tool_result("d1", "again")
        assert await everything(connection) == []
    assert received[1:-1] == [{"type": "session.commentary.append", "content": content, "delegation_id": "d1"}]


async def test_work_with_no_tool_for_it_is_answered_at_once() -> None:
    async with api(WORK, heard("a", 0, 100)) as (model, received):
        connection = await model.connect(system_message=None)
        assert await read(connection, 1) == [UserTranscript(text="a", utterance=1)]
        await everything(connection)
    assert received[1:-1] == [
        {"type": "session.commentary.append", "content": "That can't be done here.", "delegation_id": "d1"}
    ]


# --- Errors and the end ---------------------------------------------------------------------


async def test_what_goes_wrong_is_an_error_and_the_call_goes_on() -> None:
    async with api({"type": "error", "error": {"message": "No."}}, heard("a", 0, 100)) as (model, _):
        events = await everything(await model.connect(system_message=None))
    assert events == [Error(message="No."), UserTranscript(text="a", utterance=1)]


@pytest.mark.parametrize(
    ("given", "hang_up", "reason", "seconds"),
    [
        ("close_requested", False, "requested", 12),
        ("expired", True, "expired", 12),
        ("content", True, "ended", 12),
        (None, False, "requested", 7),
    ],
)
async def test_a_call_ends_with_why_and_how_long(given: str | None, hang_up: bool, reason: str, seconds: float) -> None:
    so_far = {"type": "session.usage.updated", "usage": {"seconds": 7}}
    async with api(so_far, reason=given, hang_up=hang_up) as (model, _):
        connection = await model.connect(system_message=None)
        if not hang_up:
            await connection.aclose()
        closed = (await read(connection))[-1]
        assert isinstance(closed, Closed) and (closed.reason, closed.usage.seconds) == (reason, seconds)
        assert await read(connection) == []
        await connection.aclose()

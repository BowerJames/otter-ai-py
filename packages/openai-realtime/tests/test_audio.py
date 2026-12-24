"""An openai-realtime model as audio-stream's `AudioModel`, against a WebSocket server on this
machine, which answers as each test says. Never the network."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager
from typing import Any

import pytest
from pydantic import SecretStr
from websockets.asyncio.server import ServerConnection, serve

from otter_audio_stream.config import Said, Tool
from otter_audio_stream.events import AudioEvent, Closed, Error, ModelTranscript, ToolCall, UserTranscript
from otter_audio_stream.service import AudioConnection, AudioModel
from otter_openai_realtime import openai_realtime_audio_model
from otter_openai_realtime.config import JsonObject
from otter_openai_realtime.service import OpenAIRealtimeError

PLACE: JsonObject = {"response_id": "r1", "output_index": 0, "content_index": 0}
CREATED = {"type": "response.created", "response": {"id": "r1", "status": "in_progress"}}
DONE = {"type": "response.done", "response": {"id": "r1", "status": "completed"}}
SPEECH = {"type": "input_audio_buffer.speech_started", "audio_start_ms": 0, "item_id": "u1"}


def audio(item: str, ms: int, response: str = "r1") -> JsonObject:
    """`ms` of silence, as base64: 48 zero bytes a millisecond are 64 characters."""
    return {"type": "response.output_audio.delta", **PLACE, "response_id": response, "item_id": item, "delta": "A" * 64 * ms}


def said(item: str, text: str, response: str = "r1") -> JsonObject:
    return {"type": "response.output_audio_transcript.delta", **PLACE, "response_id": response, "item_id": item, "delta": text}


def message(item: str) -> JsonObject:
    return {"type": "response.output_item.added", **PLACE, "item": {"type": "message", "id": item, "role": "assistant"}}


def call(call_id: str, status: str = "completed") -> JsonObject:
    item: JsonObject = {"type": "function_call", "id": f"f{call_id}", "status": status, "call_id": call_id, "name": "t"}
    return {"type": "response.output_item.done", **PLACE, "item": {**item, "arguments": '{"a": 1}'}}


def transcription(kind: str, **fields: object) -> dict[str, object]:
    return {"type": f"conversation.item.input_audio_transcription.{kind}", "item_id": "u1", **fields}


class Server:
    """One connection, from the server's side."""

    def __init__(self, socket: ServerConnection, received: list[dict[str, Any]]) -> None:
        self._socket = socket
        self._received = received

    async def send(self, *events: object) -> None:
        for event in events:
            await self._socket.send(json.dumps(event))

    async def receive(self) -> dict[str, Any]:
        event = json.loads(await self._socket.recv())
        assert isinstance(event, dict)
        self._received.append({key: value for key, value in event.items() if key != "event_id"})
        return event

    async def rest(self) -> None:
        """Take what is sent until the client hangs up."""
        async for data in self._socket:
            self._received.append({key: value for key, value in json.loads(data).items() if key != "event_id"})


Talk = Callable[[Server], Awaitable[None]]


@asynccontextmanager
async def api(talk: Talk, settings: JsonObject | None = None) -> AsyncIterator[tuple[AudioModel, list[dict[str, Any]]]]:
    """A model whose API is `talk` once a session has started, and what it has been sent."""
    received: list[dict[str, Any]] = []

    async def handle(socket: ServerConnection) -> None:
        server = Server(socket, received)
        await server.send({"type": "session.created", "session": {}})
        await server.receive()
        await server.send({"type": "session.updated", "session": {}})
        await talk(server)

    async with serve(handle, "127.0.0.1", 0, logger=logging.getLogger("test.server")) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        url: Any = f"http://127.0.0.1:{port}/v1"
        model: AudioModel = openai_realtime_audio_model(url, SecretStr("test-key"), {"model": "m", **(settings or {})})
        async with aclosing(model):
            yield model, received


def sends(*events: object) -> Talk:
    async def talk(server: Server) -> None:
        await server.send(*events)
        await server.rest()

    return talk


async def read(connection: AudioConnection, count: int | None = None) -> list[AudioEvent]:
    """The next `count` events, or all up to the end."""
    found: list[AudioEvent] = []
    if count == 0:
        return found
    async with asyncio.timeout(5), aclosing(connection.events()) as events:
        async for event in events:
            found.append(event)
            if len(found) == count:
                break
    return found


async def everything(connection: AudioConnection) -> list[AudioEvent]:
    """Hang up once what the server sends has come, and give all of it but `Closed`."""
    await asyncio.sleep(0.1)
    await connection.aclose()
    events = await read(connection)
    assert isinstance(events[-1], Closed)
    return events[:-1]


# --- Connecting -----------------------------------------------------------------------------


async def test_a_call_starts_with_its_message_tools_and_history() -> None:
    settings: JsonObject = {"audio": {"output": {"voice": "x"}}}
    async with api(sends(), settings) as (model, received):
        connection = await model.connect(
            system_message="Be brief.",
            tools=[Tool(name="t", description="Does it.", parameters={"type": "object"}), Tool(name="u")],
            history=[Said(role="user", text="Hi"), Said(role="assistant", text="Hello")],
        )
        await everything(connection)
    pcm = {"type": "audio/pcm", "rate": 24000}
    assert received[0]["session"] == {
        "type": "realtime",
        "instructions": "Be brief.",
        "output_modalities": ["audio"],
        "audio": {"input": {"format": pcm}, "output": {"format": pcm, "voice": "x"}},
        "tools": [
            {"type": "function", "name": "t", "description": "Does it.", "parameters": {"type": "object"}},
            {"type": "function", "name": "u", "parameters": {"type": "object", "properties": {}}},
        ],
    }
    assert [event["item"] for event in received[1:]] == [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Hello"}]},
    ]


async def test_no_system_message_and_no_tools_are_left_out() -> None:
    async with api(sends()) as (model, received):
        await everything(await model.connect(system_message=None))
    assert not {"instructions", "tools"} & set(received[0]["session"])


async def test_repeated_tool_names_are_refused() -> None:
    async with api(sends()) as (model, _):
        with pytest.raises(OpenAIRealtimeError, match="unique; repeated: t"):
            await model.connect(system_message=None, tools=[Tool(name="t"), Tool(name="t")])


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"instructions": "a", "tools": []}, "can't set instructions, tools"),
        ({"output_modalities": ["text"]}, "can't set output_modalities"),
        ({"audio": {"input": {"format": {}}}}, r"can't set audio\.input\.format"),
        ({"audio": {"input": {"turn_detection": None}}}, "needs turn detection"),
        ({"audio": {"input": {"turn_detection": {"type": "server_vad", "create_response": False}}}}, "needs turn detection"),
    ],
)
def test_settings_a_call_cant_use_are_refused(settings: JsonObject, message: str) -> None:
    url: Any = "http://127.0.0.1:1/v1"
    with pytest.raises(OpenAIRealtimeError, match=message):
        openai_realtime_audio_model(url, SecretStr("test-key"), {"model": "m", **settings})


# --- Transcripts ----------------------------------------------------------------------------


async def test_the_users_words_keep_their_place_however_late() -> None:
    talk = sends(SPEECH, CREATED, message("a1"), said("a1", "Yel"), said("a1", "low."), transcription("completed", transcript="What?"))
    async with api(talk) as (model, _):
        events = await everything(await model.connect(system_message=None))
    assert events == [
        ModelTranscript(text="Yel", utterance=2),
        ModelTranscript(text="low.", utterance=2),
        UserTranscript(text="What?", utterance=1),
    ]


async def test_a_transcript_that_came_in_pieces_isnt_repeated_whole() -> None:
    talk = sends(
        SPEECH, transcription("delta", delta="Wh"), transcription("delta", delta="at?"), transcription("completed", transcript="What?")
    )
    async with api(talk) as (model, _):
        events = await everything(await model.connect(system_message=None))
    assert events == [UserTranscript(text="Wh", utterance=1), UserTranscript(text="at?", utterance=1)]


# --- Tool calls -----------------------------------------------------------------------------


def after_start(received: list[dict[str, Any]]) -> list[object]:
    """What was sent after the session's settings: an item's output, or the event's type."""
    return [event["item"]["output"] if "item" in event else event["type"] for event in received[1:]]


async def test_the_model_goes_on_once_when_every_call_is_answered() -> None:
    # The audio after `done` is there to be read, so that `done` has been read before the answers.
    async with api(sends(CREATED, call("c1"), call("c2"), DONE, audio("a1", 1))) as (model, received):
        connection = await model.connect(system_message=None)
        assert (await read(connection, 3))[:2] == [
            ToolCall(id="c1", name="t", arguments='{"a": 1}'),
            ToolCall(id="c2", name="t", arguments='{"a": 1}'),
        ]
        await connection.send_tool_result("c2", "two")
        await connection.send_tool_result("c1", "one", is_error=True)
        with pytest.raises(OpenAIRealtimeError, match="no tool call 'c1' is waiting"):
            await connection.send_tool_result("c1", "again")
        assert await everything(connection) == []
    assert after_start(received) == ["two", "Error: one", "response.create"]


async def test_the_model_goes_on_only_after_the_response_that_called() -> None:
    asked = asyncio.Event()

    async def talk(server: Server) -> None:
        await server.send(CREATED, call("c1"))
        await server.receive()
        await server.send(said("a1", "Hm"), DONE)
        assert (await server.receive())["type"] == "response.create"
        asked.set()
        await server.rest()

    async with api(talk) as (model, received):
        connection = await model.connect(system_message=None)
        await read(connection, 1)
        await connection.send_tool_result("c1", "one")
        assert after_start(received) in ([], ["one"])
        reader = asyncio.create_task(read(connection))
        await asyncio.wait_for(asked.wait(), 5)
        await connection.aclose()
        await reader
    assert after_start(received) == ["one", "response.create"]


async def test_a_reply_refused_because_one_is_in_progress_is_asked_for_again() -> None:
    again = asyncio.Event()
    active = {"type": "error", "error": {"code": "conversation_already_has_active_response", "message": "Wait."}}

    async def talk(server: Server) -> None:
        await server.send(CREATED, call("c1"), DONE, said("a1", "."))
        await server.receive()
        await server.receive()
        other = {"id": "r2", "status": "in_progress"}
        await server.send({**CREATED, "response": other}, active, {**DONE, "response": {**other, "status": "completed"}})
        assert (await server.receive())["type"] == "response.create"
        again.set()
        await server.rest()

    async with api(talk) as (model, received):
        connection = await model.connect(system_message=None)
        await read(connection, 2)
        await connection.send_tool_result("c1", "one")
        reader = asyncio.create_task(read(connection))
        await asyncio.wait_for(again.wait(), 5)
        await connection.aclose()
        assert [event.type for event in await reader] == ["closed"]
    assert after_start(received) == ["one", "response.create", "response.create"]


async def test_a_call_cut_off_by_an_interruption_isnt_made() -> None:
    async with api(sends(CREATED, call("c1", status="incomplete"))) as (model, _):
        assert await everything(await model.connect(system_message=None)) == []


# --- Interruptions --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("played", "cuts"),
    [
        (0, [("a1", 0), ("a2", 0)]),
        (150, [("a1", 150), ("a2", 0)]),
        (300, [("a2", 100)]),
        (500, []),
        (900, []),
    ],
)
async def test_what_wasnt_played_is_cut_from_each_reply(played: int, cuts: list[tuple[str, int]]) -> None:
    talk = sends(CREATED, audio("a1", 100), audio("a1", 100), audio("a2", 300), SPEECH)
    async with api(talk) as (model, received):
        connection = await model.connect(system_message=None)
        assert [event.type for event in await read(connection, 4)] == ["audio", "audio", "audio", "interrupted"]
        await connection.report_played(played)
        await connection.report_played(played)
        await everything(connection)
    assert [(event["item_id"], event["audio_end_ms"]) for event in received[1:]] == cuts


async def test_the_rest_of_an_interrupted_reply_is_dropped_and_the_next_one_isnt() -> None:
    late = [audio("a1", 1), said("a1", "late"), {**DONE, "response": {"id": "r1", "status": "cancelled"}}]
    next_one = [{**CREATED, "response": {"id": "r2", "status": "in_progress"}}, audio("a2", 1, "r2"), said("a2", "Yes?", "r2")]
    async with api(sends(CREATED, audio("a1", 1), SPEECH, *late, *next_one)) as (model, _):
        events = await everything(await model.connect(system_message=None))
    assert [event.type for event in events] == ["audio", "interrupted", "audio", "model_transcript"]


async def test_speech_with_nothing_said_before_it_interrupts_nothing() -> None:
    async with api(sends(SPEECH, CREATED, audio("a1", 1), {**SPEECH, "item_id": "u2"}, {**SPEECH, "item_id": "u3"})) as (model, _):
        events = await everything(await model.connect(system_message=None))
    assert [event.type for event in events] == ["audio", "interrupted"]


# --- Errors and the end ---------------------------------------------------------------------


async def test_what_goes_wrong_is_an_error_and_the_call_goes_on() -> None:
    def ended(status: str, **details: object) -> dict[str, object]:
        return {"type": "response.done", "response": {"id": "r1", "status": status, "status_details": details}}

    talk = sends(
        {"type": "error", "error": {"message": "No."}},
        transcription("failed", error={"message": "Too quiet."}),
        ended("failed", error={"code": "server_error"}),
        ended("incomplete", reason="max_output_tokens"),
        ended("cancelled", reason="turn_detected"),
    )
    async with api(talk) as (model, _):
        events = await everything(await model.connect(system_message=None))
    assert events == [
        Error(message="No."),
        Error(message="the user's words weren't transcribed: Too quiet."),
        Error(message="the reply failed: server_error"),
        Error(message="the reply was cut short: max_output_tokens"),
    ]


@pytest.mark.parametrize(("hang_up", "code", "reason"), [(True, "x", "requested"), (False, "session_expired", "expired"), (False, "x", "ended")])
async def test_a_call_ends_with_why_and_what_it_used(hang_up: bool, code: str, reason: str) -> None:
    usage = {
        "input_tokens": 10,
        "output_tokens": 5,
        "input_token_details": {"audio_tokens": 4, "cached_tokens": 3},
        "output_token_details": {"audio_tokens": 2},
    }
    done = {"type": "response.done", "response": {"id": "r1", "status": "completed", "usage": usage}}

    async def talk(server: Server) -> None:
        await server.send(done, done, {"type": "error", "error": {"code": code, "message": "m"}})
        if hang_up:
            await server.rest()

    async with api(talk) as (model, _):
        connection = await model.connect(system_message=None)
        if hang_up:
            await connection.aclose()
        closed = (await read(connection))[-1]
        assert isinstance(closed, Closed) and closed.reason == reason
        assert closed.usage.model_dump(exclude_none=True) == {
            "input_tokens": 20,
            "input_audio_tokens": 8,
            "cached_tokens": 6,
            "output_tokens": 10,
            "output_audio_tokens": 4,
        }
        assert await read(connection) == []
        await connection.aclose()


async def test_audio_is_sent_as_it_is() -> None:
    async with api(sends()) as (model, received):
        connection = await model.connect(system_message=None)
        await connection.send_audio(b"\x01\xff")
        await everything(connection)
    assert received[1] == {"type": "input_audio_buffer.append", "audio": "Af8="}

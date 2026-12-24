"""Openai-realtime sessions against a WebSocket server on this machine, which answers as each test
says. Never the network."""

import asyncio
import base64
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager
from http import HTTPStatus
from typing import Any

import pytest
from pydantic import JsonValue, SecretStr
from websockets.asyncio.server import ServerConnection, serve
from websockets.http11 import Request, Response as HTTPResponse

from otter_core.errors import OtterError
from otter_openai_realtime.config import JsonObject, laid_over
from otter_openai_realtime.events import ErrorEvent, OutputAudioDelta, RealtimeEvent, ResponseDone
from otter_openai_realtime.service import OpenAIRealtimeError, OpenAIRealtimeModel, RealtimeSession, Transport

CREATED = {"type": "session.created", "event_id": "s0", "session": {"id": "sess_1"}}
UPDATED = {"type": "session.updated", "event_id": "s1", "session": {"id": "sess_1"}}

Talk = Callable[["Server"], Awaitable[None]]


class Server:
    """One connection, from the server's side."""

    def __init__(self, socket: ServerConnection) -> None:
        self.socket = socket

    async def send(self, event: object) -> None:
        await self.socket.send(json.dumps(event))

    async def receive(self) -> dict[str, Any]:
        event = json.loads(await self.socket.recv())
        assert isinstance(event, dict)
        return event

    async def start(self) -> dict[str, Any]:
        await self.send(CREATED)
        update = await self.receive()
        await self.send(UPDATED)
        return update


@asynccontextmanager
async def api(talk: Talk, *, settings: JsonObject | None = None, timeout: float = 5) -> AsyncIterator[OpenAIRealtimeModel]:
    """A model whose API is `talk`, called for each connection."""

    async def handle(socket: ServerConnection) -> None:
        await talk(Server(socket))

    async with serve(handle, "127.0.0.1", 0, logger=logging.getLogger("test.server")) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        transport = Transport(base_url=f"http://127.0.0.1:{port}/v1", api_key=SecretStr("test-key"))
        async with aclosing(OpenAIRealtimeModel(transport, settings=settings or {"model": "m"}, timeout=timeout)) as model:
            yield model


async def read(session: RealtimeSession, until: str | None = None) -> list[RealtimeEvent]:
    """The events, up to the first of type `until` or the end."""
    found: list[RealtimeEvent] = []
    async with asyncio.timeout(5), aclosing(session.events()) as events:
        async for event in events:
            found.append(event)
            if event.type == until:
                break
    return found


# --- Starting -------------------------------------------------------------------------------


async def test_a_session_starts_with_the_settings_and_those_laid_over_them() -> None:
    seen: list[Any] = []

    async def talk(server: Server) -> None:
        request = server.socket.request
        assert request is not None
        seen.extend([request.path, request.headers["Authorization"], await server.start()])

    settings: JsonObject = {"model": "m", "instructions": "a", "audio": {"output": {"voice": "x"}, "input": {"format": {}}}}
    async with api(talk, settings=settings) as model:
        session = await model.connect({"model": "n", "instructions": "b", "audio": {"output": {"voice": "y"}}})
        assert [event.type for event in await read(session)] == ["session.created", "session.updated"]
        await session.aclose()
    path, authorization, update = seen
    assert (path, authorization) == ("/v1/realtime?model=n", "Bearer test-key")
    assert update["session"] == {
        "type": "realtime",
        "instructions": "b",
        "audio": {"output": {"voice": "y"}, "input": {"format": {}}},
    }


async def test_sessions_are_separate() -> None:
    async def talk(server: Server) -> None:
        await server.start()
        await server.socket.wait_closed()

    async with api(talk) as model:
        first, second = await model.connect(), await model.connect()
        await first.aclose()
        await second.commit_audio()
        await second.aclose()


@pytest.mark.parametrize("greeted", [False, True])
async def test_an_error_while_starting_raises(greeted: bool) -> None:
    async def talk(server: Server) -> None:
        if greeted:
            await server.send(CREATED)
        await server.send({"type": "error", "error": {"type": "invalid_request_error", "message": "No such voice."}})
        await server.socket.wait_closed()

    async with api(talk) as model:
        with pytest.raises(OpenAIRealtimeError, match=r"/v1: No such voice\."):
            await model.connect()


async def test_a_connection_closed_while_starting_raises() -> None:
    async def talk(server: Server) -> None:
        await server.send(CREATED)

    async with api(talk) as model:
        with pytest.raises(OpenAIRealtimeError, match=r"closed the connection before session\.updated"):
            await model.connect()


async def test_a_server_that_closes_at_once_is_still_heard() -> None:
    async def talk(server: Server) -> None:
        await server.send(CREATED)
        await server.send({"type": "error", "error": {"message": "No credit."}})

    async with api(talk) as model:
        with pytest.raises(OpenAIRealtimeError, match=r"/v1: No credit\."):
            await model.connect()


async def test_starting_takes_no_longer_than_the_timeout() -> None:
    async def talk(server: Server) -> None:
        await server.socket.wait_closed()

    async with api(talk, timeout=0.2) as model:
        with pytest.raises(OpenAIRealtimeError, match=r"didn't start within 0\.2 seconds"):
            await model.connect()


async def test_a_refused_connection_carries_the_apis_own_message() -> None:
    def refuse(connection: ServerConnection, request: Request) -> HTTPResponse:
        return connection.respond(HTTPStatus.UNAUTHORIZED, json.dumps({"error": {"message": "Bad key."}}))

    async def talk(socket: ServerConnection) -> None: ...

    async with serve(talk, "127.0.0.1", 0, process_request=refuse) as server:
        url = f"http://127.0.0.1:{next(iter(server.sockets)).getsockname()[1]}/v1"
        model = OpenAIRealtimeModel(Transport(base_url=url, api_key=SecretStr("test-key")), settings={"model": "m"})
        with pytest.raises(OpenAIRealtimeError, match=r"/v1: HTTP 401: Bad key\."):
            await model.connect()
        await model.aclose()


async def test_an_api_that_isnt_there_raises() -> None:
    async def talk(socket: ServerConnection) -> None: ...

    async with serve(talk, "127.0.0.1", 0) as server:
        url = f"http://127.0.0.1:{next(iter(server.sockets)).getsockname()[1]}/v1"
    model = OpenAIRealtimeModel(Transport(base_url=url, api_key=SecretStr("test-key")), settings={"model": "m"}, timeout=5)
    with pytest.raises(OpenAIRealtimeError, match=r"cannot reach|didn't start"):
        await model.connect()
    await model.aclose()


@pytest.mark.parametrize(
    ("settings", "message"),
    [({}, "need a model"), ({"model": ""}, "need a model"), ({"model": "m", "type": "transcription"}, "can't set type")],
)
def test_settings_no_session_can_start_with_are_refused(settings: JsonObject, message: str) -> None:
    transport = Transport(base_url="http://127.0.0.1:1/v1", api_key=SecretStr("test-key"))
    with pytest.raises(OtterError, match=message):
        OpenAIRealtimeModel(transport, settings=settings)


def test_laid_over_merges_objects_and_replaces_the_rest() -> None:
    base: dict[str, JsonValue] = {"a": {"b": 1, "c": [1]}, "d": 1}
    assert laid_over(base, {"a": {"c": [2]}, "d": None, "e": {"f": 1}}) == {"a": {"b": 1, "c": [2]}, "d": None, "e": {"f": 1}}
    assert base == {"a": {"b": 1, "c": [1]}, "d": 1}


# --- Sending --------------------------------------------------------------------------------

ITEM: JsonObject = {"type": "function_call_output", "call_id": "c", "output": "{}"}


@pytest.mark.parametrize(
    ("send", "sent"),
    [
        (lambda s: s.append_audio(b"\x01\xff"), {"type": "input_audio_buffer.append", "audio": "Af8="}),
        (lambda s: s.commit_audio(), {"type": "input_audio_buffer.commit"}),
        (lambda s: s.clear_audio(), {"type": "input_audio_buffer.clear"}),
        (lambda s: s.create_item(ITEM), {"type": "conversation.item.create", "item": ITEM}),
        (
            lambda s: s.create_item(ITEM, previous_item_id="root"),
            {"type": "conversation.item.create", "item": ITEM, "previous_item_id": "root"},
        ),
        (
            lambda s: s.truncate_item("i", 1500),
            {"type": "conversation.item.truncate", "item_id": "i", "content_index": 0, "audio_end_ms": 1500},
        ),
        (lambda s: s.delete_item("i"), {"type": "conversation.item.delete", "item_id": "i"}),
        (lambda s: s.create_response(), {"type": "response.create"}),
        (
            lambda s: s.create_response({"conversation": "none"}),
            {"type": "response.create", "response": {"conversation": "none"}},
        ),
        (lambda s: s.cancel_response(), {"type": "response.cancel"}),
        (lambda s: s.cancel_response("r"), {"type": "response.cancel", "response_id": "r"}),
        (
            lambda s: s.update({"instructions": "b"}),
            {"type": "session.update", "session": {"type": "realtime", "instructions": "b"}},
        ),
        (lambda s: s.send({"type": "brand.new", "x": 1}), {"type": "brand.new", "x": 1}),
    ],
)
async def test_each_command_is_sent_as_the_standard_writes_it(
    send: Callable[[RealtimeSession], Awaitable[str]], sent: JsonObject
) -> None:
    received: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def talk(server: Server) -> None:
        await server.start()
        received.put_nowait(await server.receive())

    async with api(talk) as model:
        session = await model.connect()
        event_id = await send(session)
        assert await asyncio.wait_for(received.get(), 5) == {**sent, "event_id": event_id}
        await session.aclose()


async def test_an_event_keeps_an_id_of_its_own_and_an_error_names_it() -> None:
    async def talk(server: Server) -> None:
        await server.start()
        event = await server.receive()
        await server.send({"type": "error", "error": {"type": "t", "message": "No.", "event_id": event["event_id"]}})

    async with api(talk) as model:
        session = await model.connect()
        assert await session.send({"type": "response.cancel", "event_id": "mine"}) == "mine"
        error = (await read(session))[-1]
        assert isinstance(error, ErrorEvent) and error.error.event_id == "mine"
        await session.aclose()


async def test_sending_once_the_session_is_over_raises() -> None:
    async def talk(server: Server) -> None:
        await server.start()

    async with api(talk) as model:
        session = await model.connect()
        await read(session)
        with pytest.raises(OpenAIRealtimeError, match="the session is over"):
            await session.commit_audio()
        await session.aclose()


# --- Receiving ------------------------------------------------------------------------------

AUDIO = {
    "type": "response.output_audio.delta",
    "response_id": "r",
    "item_id": "i",
    "output_index": 0,
    "content_index": 0,
    "delta": base64.b64encode(b"\x00\xff\xfe\x01").decode(),
}


def sends(*events: object) -> Talk:
    async def talk(server: Server) -> None:
        await server.start()
        for event in events:
            await server.send(event)

    return talk


async def test_audio_is_bytes_and_base64_in_json() -> None:
    async with api(sends(AUDIO)) as model:
        session = await model.connect()
        event = (await read(session))[-1]
        assert isinstance(event, OutputAudioDelta) and event.delta == b"\x00\xff\xfe\x01"
        assert event.model_dump(mode="json")["delta"] == AUDIO["delta"]
        await session.aclose()


async def test_an_error_doesnt_end_the_events_and_unknown_fields_are_kept() -> None:
    done = {"type": "response.done", "response": {"id": "r", "status": "failed", "status_details": {"error": {"code": "c"}}, "new": 1}}
    async with api(sends({"type": "error", "error": {"message": "No."}}, done)) as model:
        session = await model.connect()
        error, event = (await read(session))[-2:]
        assert isinstance(error, ErrorEvent) and error.error.message == "No."
        assert isinstance(event, ResponseDone) and event.response.status_details is not None
        assert event.response.status_details.error is not None and event.response.status_details.error.code == "c"
        assert event.response.model_extra == {"new": 1}
        await session.aclose()


async def test_an_unknown_event_is_logged_and_skipped(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, "otter_openai_realtime.service")
    async with api(sends({"type": "brand.new"}, {"no": "type"}, {"type": "input_audio_buffer.cleared"})) as model:
        session = await model.connect()
        assert [event.type for event in await read(session)][2:] == ["input_audio_buffer.cleared"]
        await session.aclose()
    assert "skipped event 3, of type brand.new" in caplog.text
    assert "skipped event 4, of type None" in caplog.text


@pytest.mark.parametrize(
    ("event", "message"),
    [
        ({"type": "response.done", "response": {"id": "r"}}, r"event 3 \(response\.done\): response\.status: Field required"),
        ({**AUDIO, "delta": "*"}, r"event 3 \(response\.output_audio\.delta\): delta: .*not base64"),
        ([], "isn't a JSON object"),
    ],
)
async def test_an_event_that_breaks_the_standard_raises(event: object, message: str) -> None:
    async with api(sends(event)) as model:
        session = await model.connect()
        with pytest.raises(OpenAIRealtimeError, match=message):
            await read(session)
        await session.aclose()


async def test_a_lost_connection_raises() -> None:
    async def talk(server: Server) -> None:
        await server.start()
        server.socket.transport.abort()

    async with api(talk) as model:
        session = await model.connect()
        with pytest.raises(OpenAIRealtimeError, match="the connection was lost"):
            await read(session)
        await session.aclose()


async def test_a_later_reader_goes_on_where_the_last_one_stopped() -> None:
    async with api(sends({"type": "input_audio_buffer.cleared"}, AUDIO)) as model:
        session = await model.connect()
        assert len(await read(session, until="session.created")) == 1
        assert len(await read(session, until="input_audio_buffer.cleared")) == 2
        assert [event.type for event in await read(session)] == ["response.output_audio.delta"]
        await session.aclose()


async def test_one_reader_at_a_time_and_closing_ends_it() -> None:
    async def talk(server: Server) -> None:
        await server.start()
        await server.socket.wait_closed()

    async with api(talk) as model:
        session = await model.connect()
        reader = asyncio.create_task(read(session))
        await asyncio.sleep(0.05)
        with pytest.raises(OpenAIRealtimeError, match="one reader at a time"):
            await read(session)
        await session.aclose()
        assert [event.type for event in await reader] == ["session.created", "session.updated"]


# --- Logging --------------------------------------------------------------------------------


async def test_debug_logs_events_but_never_the_key_or_the_audio(caplog: pytest.LogCaptureFixture) -> None:
    async def talk(server: Server) -> None:
        await server.start()
        await server.receive()
        await server.send(AUDIO)

    caplog.set_level(logging.DEBUG)
    async with api(talk) as model:
        session = await model.connect()
        await session.append_audio(b"\x00\xff\xfe\x01")
        await read(session)
        await session.aclose()
    logged = [record.getMessage() for record in caplog.records if not record.name.startswith("test.server")]
    assert any("sent: " in line and "input_audio_buffer.append" in line and "<8 base64 characters>" in line for line in logged)
    assert any("received: " in line and "<8 base64 characters>" in line for line in logged)
    assert not [line for line in logged if "test-key" in line or str(AUDIO["delta"]) in line]

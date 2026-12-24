"""Openai-live sessions against a WebSocket server on this machine, which answers as each test says.
Never the network."""

import asyncio
import base64
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager
from http import HTTPStatus
from typing import Any

import pytest
from pydantic import SecretStr
from websockets.asyncio.server import ServerConnection, serve
from websockets.http11 import Request, Response

from otter_openai_live.config import JsonObject
from otter_openai_live.events import ErrorEvent, LiveEvent, OutputAudioDelta, ResponseEvent, SessionClosed
from otter_openai_live.service import LiveSession, OpenAILiveError, OpenAILiveModel, Transport

STARTED = {"type": "session.started", "event_id": "s0", "session": {"id": "live_1"}}
CLOSED = {"type": "session.closed", "event_id": "s9", "reason": "close_requested", "usage": {"seconds": 12}}
HEARD = {"type": "session.input_transcript.delta", "delta": "Hi", "start_ms": 0, "end_ms": 200}

Talk = Callable[["Server"], Awaitable[None]]


class Server:
    """One connection, from the server's side."""

    def __init__(self, socket: ServerConnection) -> None:
        self.socket = socket

    async def send(self, *events: object) -> None:
        for event in events:
            await self.socket.send(json.dumps(event))

    async def receive(self) -> dict[str, Any]:
        event = json.loads(await self.socket.recv())
        assert isinstance(event, dict)
        return event

    async def start(self) -> dict[str, Any]:
        start = await self.receive()
        await self.send(STARTED)
        return start

    async def close(self) -> None:
        assert (await self.receive())["type"] == "session.close"
        await self.send(CLOSED)


@asynccontextmanager
async def api(
    talk: Talk, *, settings: JsonObject | None = None, timeout: float = 5, close_timeout: float = 5
) -> AsyncIterator[OpenAILiveModel]:
    """A model whose API is `talk`, called for each connection."""

    async def handle(socket: ServerConnection) -> None:
        await talk(Server(socket))

    async with serve(handle, "127.0.0.1", 0, logger=logging.getLogger("test.server")) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        transport = Transport(base_url=f"http://127.0.0.1:{port}/v1", api_key=SecretStr("test-key"))
        model = OpenAILiveModel(transport, settings=settings or {"model": "m"}, timeout=timeout, close_timeout=close_timeout)
        async with aclosing(model):
            yield model


def sends(*events: object) -> Talk:
    """Starts, sends these, and closes when asked."""

    async def talk(server: Server) -> None:
        await server.start()
        await server.send(*events)
        await server.close()

    return talk


async def read(session: LiveSession, until: str | None = None) -> list[LiveEvent]:
    """The events, up to the first of type `until` or the end."""
    found: list[LiveEvent] = []
    async with asyncio.timeout(5), aclosing(session.events()) as events:
        async for event in events:
            found.append(event)
            if event.type == until:
                break
    return found


def types(events: list[LiveEvent]) -> list[str]:
    return [event.type for event in events]


# --- Starting -------------------------------------------------------------------------------


async def test_a_session_starts_with_the_settings_and_those_laid_over_them() -> None:
    seen: list[Any] = []

    async def talk(server: Server) -> None:
        request = server.socket.request
        assert request is not None
        seen.extend([request.path, request.headers["Authorization"], await server.start()])
        await server.close()

    settings: JsonObject = {"model": "m", "instructions": "a", "audio": {"output": {"voice": "x"}, "format": {}}}
    async with api(talk, settings=settings) as model:
        session = await model.connect({"instructions": "b", "audio": {"output": {"voice": "y"}}})
        await session.aclose()
    path, authorization, start = seen
    assert (path, authorization, start["type"]) == ("/v1/live/sessions", "Bearer test-key", "session.start")
    assert start["session"] == {"model": "m", "instructions": "b", "audio": {"output": {"voice": "y"}, "format": {}}}


async def test_an_error_while_starting_raises_even_from_a_server_that_closes_at_once() -> None:
    async def talk(server: Server) -> None:
        await server.send({"type": "error", "error": {"type": "invalid_request_error", "message": "No such voice."}})

    async with api(talk) as model:
        with pytest.raises(OpenAILiveError, match=r"/v1: No such voice\."):
            await model.connect()


async def test_an_error_about_the_backends_settings_doesnt_stop_the_session_starting() -> None:
    async def talk(server: Server) -> None:
        await server.receive()
        await server.send({"type": "error", "error": {"code": "responses_validation_failed", "message": "Bad tool."}}, STARTED)
        await server.close()

    async with api(talk) as model:
        session = await model.connect()
        await session.aclose()
        assert types(await read(session)) == ["error", "session.started", "session.closed"]


async def test_a_connection_closed_while_starting_raises() -> None:
    async def talk(server: Server) -> None:
        await server.receive()

    async with api(talk) as model:
        with pytest.raises(OpenAILiveError, match=r"closed the connection before session\.started"):
            await model.connect()


async def test_starting_takes_no_longer_than_the_timeout() -> None:
    async def talk(server: Server) -> None:
        await server.socket.wait_closed()

    async with api(talk, timeout=0.2) as model:
        with pytest.raises(OpenAILiveError, match=r"didn't start within 0\.2 seconds"):
            await model.connect()


async def test_a_refused_connection_carries_the_apis_own_message() -> None:
    def refuse(connection: ServerConnection, request: Request) -> Response:
        return connection.respond(HTTPStatus.UNAUTHORIZED, json.dumps({"error": {"message": "Bad key."}}))

    async def talk(socket: ServerConnection) -> None: ...

    async with serve(talk, "127.0.0.1", 0, process_request=refuse) as server:
        url = f"http://127.0.0.1:{next(iter(server.sockets)).getsockname()[1]}/v1"
        model = OpenAILiveModel(Transport(base_url=url, api_key=SecretStr("test-key")), settings={"model": "m"})
        with pytest.raises(OpenAILiveError, match=r"/v1: HTTP 401: Bad key\."):
            await model.connect()
        await model.aclose()


def test_settings_need_a_model() -> None:
    transport = Transport(base_url="http://127.0.0.1:1/v1", api_key=SecretStr("test-key"))
    with pytest.raises(OpenAILiveError, match="need a model"):
        OpenAILiveModel(transport, settings={"instructions": "a"})


# --- Sending --------------------------------------------------------------------------------

ITEM: JsonObject = {"type": "function_call_output", "call_id": "c", "output": "{}"}


@pytest.mark.parametrize(
    ("send", "sent"),
    [
        (lambda s: s.append_audio(b"\x01\xff"), {"type": "session.input_audio.append", "audio": "Af8="}),
        (lambda s: s.mute(), {"type": "session.input_audio.mute"}),
        (lambda s: s.unmute(), {"type": "session.input_audio.unmute"}),
        (
            lambda s: s.append_instructions("a"),
            {"type": "session.instructions.append", "content": "a", "delegation_id": None},
        ),
        (
            lambda s: s.append_thinking("", "d"),
            {"type": "session.thinking.append", "content": "", "delegation_id": "d"},
        ),
        (
            lambda s: s.append_commentary("a", "d"),
            {"type": "session.commentary.append", "content": "a", "delegation_id": "d"},
        ),
        (lambda s: s.create_response_item(ITEM), {"type": "response.item.create", "item": ITEM}),
        (lambda s: s.create_response(), {"type": "response.create"}),
        (lambda s: s.update({"delegation": {}}), {"type": "session.update", "session": {"delegation": {}}}),
        (lambda s: s.send({"type": "brand.new", "event_id": "mine"}), {"type": "brand.new"}),
    ],
)
async def test_each_command_is_sent_as_the_standard_writes_it(
    send: Callable[[LiveSession], Awaitable[str]], sent: JsonObject
) -> None:
    received: list[dict[str, Any]] = []

    async def talk(server: Server) -> None:
        await server.start()
        received.append(await server.receive())
        await server.close()

    async with api(talk) as model:
        session = await model.connect()
        event_id = await send(session)
        await session.aclose()
    assert received == [{**sent, "event_id": event_id}]


# --- Receiving ------------------------------------------------------------------------------

AUDIO = {"type": "session.output_audio.delta", "delta": base64.b64encode(b"\x00\xff\xfe\x01").decode()}


async def test_events_are_typed_with_audio_as_bytes_and_unknown_fields_kept() -> None:
    nested = {"type": "response.output_item.done", "item": {"type": "function_call", "call_id": "c"}}
    error = {"type": "error", "error": {"message": "No.", "client_event_id": "mine"}, "new": 1}
    talk = sends(AUDIO, {"type": "response.event", "delegation_id": "d", "event": nested}, error)
    async with api(talk) as model:
        session = await model.connect()
        await session.aclose()
        _, audio, response, failure, closed = await read(session)
    assert isinstance(audio, OutputAudioDelta) and audio.delta == b"\x00\xff\xfe\x01"
    assert audio.model_dump(mode="json")["delta"] == AUDIO["delta"]
    assert isinstance(response, ResponseEvent) and (response.delegation_id, response.event) == ("d", nested)
    assert isinstance(failure, ErrorEvent) and failure.error.client_event_id == "mine" and failure.model_extra == {"new": 1}
    assert isinstance(closed, SessionClosed) and closed.usage is not None and closed.usage.seconds == 12


async def test_an_unknown_event_is_logged_and_skipped(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, "otter_openai_live.service")
    async with api(sends({"type": "brand.new"}, HEARD)) as model:
        session = await model.connect()
        await session.aclose()
        assert types(await read(session)) == ["session.started", HEARD["type"], "session.closed"]
    assert "skipped event 2, of type brand.new" in caplog.text


async def test_an_event_that_breaks_the_standard_raises() -> None:
    async with api(sends({**HEARD, "delta": None})) as model:
        session = await model.connect()
        with pytest.raises(OpenAILiveError, match=r"event 2 \(session\.input_transcript\.delta\): delta: "):
            await read(session)
        await session.aclose()


@pytest.mark.parametrize("abort", [True, False])
async def test_a_connection_that_ends_without_session_closed_raises(abort: bool) -> None:
    async def talk(server: Server) -> None:
        await server.start()
        if abort:
            server.socket.transport.abort()

    async with api(talk) as model:
        session = await model.connect()
        with pytest.raises(OpenAILiveError, match=r"was lost" if abort else r"without session\.closed"):
            await read(session)
        with pytest.raises(OpenAILiveError, match="the session is over"):
            await session.mute()
        await session.aclose()


async def test_a_session_the_server_closes_ends_its_events() -> None:
    async def talk(server: Server) -> None:
        await server.start()
        await server.send({**CLOSED, "reason": "expired"})
        await server.socket.wait_closed()

    async with api(talk) as model:
        session = await model.connect()
        last = (await read(session))[-1]
        assert isinstance(last, SessionClosed) and last.reason == "expired"
        assert await read(session) == []
        await session.aclose()


async def test_a_later_reader_goes_on_where_the_last_one_stopped() -> None:
    async with api(sends(HEARD, AUDIO)) as model:
        session = await model.connect()
        assert types(await read(session, until="session.started")) == ["session.started"]
        assert types(await read(session, until="session.output_audio.delta")) == [HEARD["type"], AUDIO["type"]]
        await session.aclose()


# --- Closing --------------------------------------------------------------------------------


async def test_closing_waits_for_the_server_and_keeps_what_came_meanwhile(caplog: pytest.LogCaptureFixture) -> None:
    async with api(sends(HEARD)) as model:
        session = await model.connect()
        await session.aclose()
        await session.aclose()
        assert types(await read(session)) == ["session.started", HEARD["type"], "session.closed"]
    assert "unconfirmed" not in caplog.text


async def test_closing_leaves_the_last_events_to_whoever_is_reading() -> None:
    async with api(sends(HEARD)) as model:
        session = await model.connect()
        reader = asyncio.create_task(read(session))
        await asyncio.sleep(0.05)
        with pytest.raises(OpenAILiveError, match="one reader at a time"):
            await read(session)
        await session.aclose()
        assert types(await reader) == ["session.started", HEARD["type"], "session.closed"]


@pytest.mark.parametrize("reading", [False, True])
async def test_a_session_not_confirmed_in_time_is_closed_with_a_warning(
    reading: bool, caplog: pytest.LogCaptureFixture
) -> None:
    async def talk(server: Server) -> None:
        await server.start()
        await server.socket.wait_closed()

    async with api(talk, close_timeout=0.2) as model:
        session = await model.connect()
        reader = asyncio.create_task(read(session)) if reading else None
        await asyncio.sleep(0.05)
        await asyncio.wait_for(session.aclose(), 5)
        if reader is not None:
            assert types(await reader) == ["session.started"]
    assert "its usage is unconfirmed" in caplog.text


async def test_a_session_already_lost_closes_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    async def talk(server: Server) -> None:
        await server.start()
        server.socket.transport.abort()

    async with api(talk) as model:
        session = await model.connect()
        await asyncio.sleep(0.05)
        await session.aclose()
    assert "its usage is unconfirmed" in caplog.text


# --- Logging --------------------------------------------------------------------------------


async def test_debug_logs_events_but_never_the_key_or_the_audio(caplog: pytest.LogCaptureFixture) -> None:
    async def talk(server: Server) -> None:
        await server.start()
        await server.receive()
        await server.send(AUDIO)
        await server.close()

    caplog.set_level(logging.DEBUG)
    async with api(talk) as model:
        session = await model.connect()
        await session.append_audio(b"\x00\xff\xfe\x01")
        await session.aclose()
    logged = [record.getMessage() for record in caplog.records if not record.name.startswith("test.server")]
    assert any("sent: " in line and "input_audio.append" in line and "<8 base64 characters>" in line for line in logged)
    assert any("received: " in line and "<8 base64 characters>" in line for line in logged)
    assert not [line for line in logged if "test-key" in line or str(AUDIO["delta"]) in line]

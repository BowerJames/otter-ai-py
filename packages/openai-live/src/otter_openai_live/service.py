"""Openai-live audio models: the Live standard as written, over a WebSocket. Async and CLI-free.

A Live conversation is a session in which both sides listen and speak at once. It has no turns: the
model decides when to speak, and no event marks where an utterance ends. So a model here isn't
model-stream's `Model`; it opens sessions.

    model = openai_live_model(base_url=..., api_key=..., settings={"model": ...})
    session = await model.connect()
    async with contextlib.aclosing(session), contextlib.aclosing(session.events()) as events:
        await session.append_audio(chunk)          # from another task, without pause
        async for event in events:
            ...
    await model.aclose()

As a component:

    factory: otter_openai_live:openai_live_model
    config:
      base_url: https://api.openai.com/v1
      api_key: !secret OPENAI_API_KEY
      settings: {model: some-model, instructions: Be brief., delegation: {type: client}}

It has three parts. The `Transport` opens a `Connection` through the SDK, which keeps auth and
errors; a connection sends and receives JSON, exactly as sent. `LiveSession` is one conversation
over a connection: a method for each common client event, and the server's events, read by the
models in events.py. `OpenAILiveModel` joins them, with the settings each session starts with.
Providers build a model from these parts; the factory builds one that speaks the standard.

The model has no tools: it delegates work, as `settings.delegation` says when the session starts.
To the client: `session.delegation.created` says that there is work but not what it is, which the
application takes from the transcripts; results go back with `append_commentary` (to be said) or
`append_thinking` (to be known), under the delegation's id. To a Responses model the API runs: its
events arrive in `response.event`, each function call it makes is answered with
`create_response_item`, and `create_response` then lets it go on.

Input audio must keep coming at the pace of speech, silence included. A session is charged by the
second until it is closed, so close it: `aclose` waits for the server to confirm. Nothing
reconnects: a new connection is a new session.

At DEBUG the connection logs each event sent and received, with audio as its size; never the key.
"""

import asyncio
import base64
import contextlib
import json
import logging
from collections.abc import AsyncGenerator, Mapping
from typing import Annotated, cast
from uuid import uuid4

import openai
from openai import AsyncOpenAI
from openai.resources.live.live import AsyncLiveConnection
from openai.types.websocket_connection_options import WebSocketConnectionOptions
from pydantic import Field, HttpUrl, JsonValue, SecretStr, ValidationError
from websockets.exceptions import ConnectionClosed, ConnectionClosedOK

from otter_core.errors import OtterError
from otter_openai_live.config import JsonObject, laid_over
from otter_openai_live.events import EVENTS, LiveEvent

__all__ = [
    "Connection",
    "ConnectionOver",
    "LiveSession",
    "OpenAILiveError",
    "OpenAILiveModel",
    "Transport",
    "openai_live_model",
]

logger = logging.getLogger(__name__)

# The websockets library logs the handshake's headers at DEBUG, the API key among them: its logger
# here stays above that, whatever level the application logs at.
_websocket_logger = logging.getLogger(f"{__name__}.websocket")
_websocket_logger.setLevel(logging.INFO)


class OpenAILiveError(OtterError):
    """The API refused the session or could not be reached, the connection was lost, or an event
    broke the standard."""


class ConnectionOver(OpenAILiveError):
    """The connection is closed: an event could not be sent, or no more can come."""


# --- Transport ------------------------------------------------------------------------------


class Transport:
    """Opens connections to a Live API. Holds one SDK client, for its address and auth."""

    def __init__(self, *, base_url: str, api_key: SecretStr) -> None:
        self.base_url = base_url
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key.get_secret_value())

    async def connect(self) -> "Connection":
        """Open a connection. The session starts with its first event."""
        options = {"use_sdk_errors": True, "logger": _websocket_logger}
        try:
            connection = await self._client.live.connect(
                websocket_connection_options=cast(WebSocketConnectionOptions, options)
            ).enter()
        except openai.APIStatusError as exc:
            detail = _provider_message(exc.body) or exc.message
            raise OpenAILiveError(f"{self.base_url}: HTTP {exc.status_code}: {detail}") from exc
        except openai.APIConnectionError as exc:
            raise OpenAILiveError(f"cannot reach {self.base_url}: {exc}") from exc
        except openai.APIError as exc:
            raise OpenAILiveError(f"{self.base_url}: {exc.message}") from exc
        return Connection(connection, base_url=self.base_url)

    async def aclose(self) -> None:
        """Close the SDK client. Connections already open are their holders' to close."""
        await self._client.close()


def _provider_message(body: object) -> str | None:
    """The API's own error text from an SDK error body, if it has one."""
    if isinstance(body, dict):
        error = body.get("error", body)
        message = error.get("message") if isinstance(error, dict) else None
        return message if isinstance(message, str) and message else None
    return body.strip() or None if isinstance(body, str) else None


class Connection:
    """An open WebSocket: events as JSON, exactly as sent, each way."""

    def __init__(self, connection: AsyncLiveConnection, *, base_url: str) -> None:
        self.base_url = base_url
        self._connection = connection

    async def send(self, event: JsonObject) -> None:
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("%s sent: %s", self.base_url, _logged(event))
        try:
            await self._connection.send_raw(json.dumps(event))
        except ConnectionClosed as exc:
            raise ConnectionOver(f"{self.base_url}: the session is over: {exc}") from exc

    async def receive(self) -> JsonObject | None:
        """The next event, or None once the connection has been closed properly, by either side. One
        that was lost raises. Safe to cancel: no event is lost."""
        try:
            data = await self._connection.recv_bytes()
        except ConnectionClosedOK:
            return None
        except ConnectionClosed as exc:
            raise ConnectionOver(f"{self.base_url}: the connection was lost: {exc}") from exc
        try:
            event = json.loads(data)
        except ValueError as exc:
            raise OpenAILiveError(f"{self.base_url}: sent something that isn't JSON") from exc
        if not isinstance(event, dict):
            raise OpenAILiveError(f"{self.base_url}: sent an event that isn't a JSON object")
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("%s received: %s", self.base_url, _logged(event))
        return event

    async def aclose(self) -> None:
        await self._connection.close()


def _logged(event: JsonObject) -> str:
    """The event as JSON, its audio given as a size."""
    field = {"session.input_audio.append": "audio", "session.output_audio.delta": "delta"}.get(str(event.get("type")))
    audio = event.get(field) if field else None
    return json.dumps({**event, field: f"<{len(audio)} base64 characters>"} if field and isinstance(audio, str) else event)


# --- A session ------------------------------------------------------------------------------


class LiveSession:
    """One conversation, open until either side closes it. `OpenAILiveModel.connect` starts one.

    Each method that sends a client event returns the event's id, which an `error` about it carries
    as `error.client_event_id`. They return once it is sent: what comes of it arrives in `events()`.
    Ids are made here unless an event given to `send` has its own.
    """

    def __init__(self, connection: Connection, *, received: list[JsonObject], close_timeout: float) -> None:
        self._connection = connection
        self._received = received
        """Events read but not yet yielded: while the session started, or closed."""
        self._close_timeout = close_timeout
        self._number = 0
        self._reading = False
        self._closing = False
        self._confirmed = False
        self._over = asyncio.Event()
        """Set once nothing more will come."""

    async def events(self) -> AsyncGenerator[LiveEvent]:
        """The server's events in order, each once, from `session.started` to `session.closed`.
        Events of a type not known here are logged and skipped. An `error` is yielded like any
        other: the session usually carries on. A connection that ends without `session.closed`
        raises, unless it was `aclose` that ended it.

        One reader at a time. Closing the generator doesn't end the session, and the next one goes
        on from there, even after `aclose`; but keep reading, since a connection nobody reads is
        dropped in time."""
        self._start_reading()
        try:
            while (data := self._received.pop(0) if self._received else await self._receive()) is not None:
                self._number += 1
                if (event := self._read(data)) is not None:
                    yield event
        finally:
            self._reading = False

    def _start_reading(self) -> None:
        if self._reading:
            raise OpenAILiveError("the session's events are already being read: a session has one reader at a time")
        self._reading = True

    async def _receive(self) -> JsonObject | None:
        """The next event from the connection, or None once the session is over."""
        if self._over.is_set():
            return None
        try:
            data = await self._connection.receive()
            if data is None and not self._closing:
                raise ConnectionOver(f"{self._connection.base_url}: closed the connection without session.closed")
        except ConnectionOver:
            self._over.set()
            if self._closing:
                return None
            raise
        if data is None or data.get("type") == "session.closed":
            self._confirmed = data is not None
            self._over.set()
        return data

    def _read(self, data: JsonObject) -> LiveEvent | None:
        kind = data.get("type")
        model = EVENTS.get(kind) if isinstance(kind, str) else None
        if model is None:
            logger.info("%s: skipped event %d, of type %s", self._connection.base_url, self._number, kind)
            return None
        try:
            return model.model_validate(data)
        except ValidationError as exc:
            error = exc.errors()[0]
            where = ".".join(str(part) for part in error["loc"])
            raise OpenAILiveError(
                f"{self._connection.base_url}: event {self._number} ({kind}): {where}: {error['msg']}"
            ) from exc

    async def send(self, event: JsonObject) -> str:
        """Send any client event, as the standard writes it."""
        event_id = event.get("event_id")
        if not isinstance(event_id, str):
            event_id = f"event_{uuid4().hex}"
        await self._connection.send({**event, "event_id": event_id})
        return event_id

    async def update(self, session: JsonObject) -> str:
        """Change the session's settings. The standard fixes most when the session starts: only a
        Responses delegation's own can change."""
        return await self.send({"type": "session.update", "session": session})

    # Input audio

    async def append_audio(self, audio: bytes) -> str:
        """Send the next of the user's audio, raw, in the session's format."""
        return await self.send({"type": "session.input_audio.append", "audio": base64.b64encode(audio).decode()})

    async def mute(self) -> str:
        """Stop the model hearing the user. The session goes on."""
        return await self.send({"type": "session.input_audio.mute"})

    async def unmute(self) -> str:
        return await self.send({"type": "session.input_audio.unmute"})

    # Telling the model things

    async def append_instructions(self, content: str, delegation_id: str | None = None) -> str:
        """Direct the model, as its instructions do. May interrupt it."""
        return await self._append("instructions", content, delegation_id)

    async def append_thinking(self, content: str, delegation_id: str | None = None) -> str:
        """Let the model know something, without having it speak."""
        return await self._append("thinking", content, delegation_id)

    async def append_commentary(self, content: str, delegation_id: str | None = None) -> str:
        """Have the model say something, in its own words."""
        return await self._append("commentary", content, delegation_id)

    async def _append(self, kind: str, content: str, delegation_id: str | None) -> str:
        """The standard wants the delegation named even when there is none."""
        return await self.send({"type": f"session.{kind}.append", "content": content, "delegation_id": delegation_id})

    # The backend, with Responses delegation

    async def create_response_item(self, item: JsonObject) -> str:
        """Give the backend an item: a function's output, a message. It doesn't go on until
        `create_response`."""
        return await self.send({"type": "response.item.create", "item": item})

    async def create_response(self) -> str:
        """Have the backend go on, once every function call it made has its output."""
        return await self.send({"type": "response.create"})

    async def aclose(self) -> None:
        """End the session, wait for the server to confirm it with `session.closed` (its final
        usage), then close the connection. What arrives meanwhile stays to be read from
        `events()`. A session that isn't confirmed in time is closed all the same, with a warning."""
        if self._closing:
            return
        self._closing = True
        try:
            if not self._over.is_set():
                # A server that has already closed the connection may have confirmed it first.
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(self._close_timeout):
                        with contextlib.suppress(ConnectionOver):
                            await self.send({"type": "session.close"})
                        await self._drain()
            if not self._confirmed:
                logger.warning("%s: the session ended without session.closed: its usage is unconfirmed", self._connection.base_url)
        finally:
            self._over.set()
            await self._connection.aclose()

    async def _drain(self) -> None:
        """Wait until the session is over: whoever is reading its events sees it, or this does."""
        if self._reading:
            await self._over.wait()
            return
        self._start_reading()
        try:
            while (data := await self._receive()) is not None:
                self._received.append(data)
        finally:
            self._reading = False


# --- The model ------------------------------------------------------------------------------


class OpenAILiveModel:
    """A model over openai-live: each `connect` starts a session of its own. `settings` are the
    session's, as the standard writes them; `timeout` is how long starting one may take, and
    `close_timeout` how long closing one waits for the server to confirm it."""

    def __init__(
        self, transport: Transport, *, settings: Mapping[str, JsonValue], timeout: float = 30, close_timeout: float = 15
    ) -> None:
        _check(settings)
        self._transport = transport
        self._settings = dict(settings)
        self._timeout = timeout
        self._close_timeout = close_timeout

    async def connect(self, session: JsonObject | None = None) -> LiveSession:
        """Start a session with the model's settings and `session` laid over them (objects are
        merged), and return it once the server has taken them. What the server refuses raises."""
        settings = laid_over(self._settings, session or {})
        _check(settings)
        base_url = self._transport.base_url
        try:
            async with asyncio.timeout(self._timeout):
                connection = await self._transport.connect()
                try:
                    received = await _started(connection, settings)
                    return LiveSession(connection, received=received, close_timeout=self._close_timeout)
                except BaseException:
                    await connection.aclose()
                    raise
        except TimeoutError as exc:
            raise OpenAILiveError(f"{base_url}: the session didn't start within {self._timeout:g} seconds") from exc

    async def aclose(self) -> None:
        """Close the transport. Sessions already started are their holders' to close."""
        await self._transport.aclose()


async def _started(connection: Connection, settings: JsonObject) -> list[JsonObject]:
    """Start the session, and return the events that came until it had started."""
    received: list[JsonObject] = []
    # A server that has already closed the connection may have said why: that is read below.
    with contextlib.suppress(ConnectionOver):
        await connection.send({"type": "session.start", "session": settings, "event_id": f"event_{uuid4().hex}"})
    while True:
        event = await connection.receive()
        if event is None:
            raise OpenAILiveError(f"{connection.base_url}: closed the connection before session.started")
        if event.get("type") == "error" and not _about_backend(event):
            raise OpenAILiveError(f"{connection.base_url}: {_provider_message(event) or json.dumps(event)}")
        received.append(event)
        if event.get("type") == "session.started":
            return received


def _about_backend(event: JsonObject) -> bool:
    """Whether an error is about the Responses backend's settings, which the API checks in its own
    time: the session starts regardless, and `update` can correct them."""
    error = event.get("error")
    return isinstance(error, dict) and error.get("code") == "responses_validation_failed"


def _check(settings: Mapping[str, JsonValue]) -> None:
    """Refuse settings that no session can start with."""
    model = settings.get("model")
    if not isinstance(model, str) or not model:
        raise OpenAILiveError("settings need a model: the provider's model identifier")


def openai_live_model(
    base_url: Annotated[HttpUrl, Field(description="Base URL of the API, as http(s): /live/sessions is added to it.")],
    api_key: Annotated[SecretStr, Field(description="API key; give it with !secret NAME.")],
    settings: Annotated[
        dict[str, JsonValue],
        Field(description="The session as JSON, sent as given: model (required), instructions, delegation, audio, ..."),
    ],
    timeout: Annotated[float, Field(gt=0, description="How long starting a session may take, in seconds.")] = 30,
    close_timeout: Annotated[
        float, Field(gt=0, description="How long closing a session waits for the server to confirm it, in seconds.")
    ] = 15,
) -> OpenAILiveModel:
    """An openai-live model that speaks the standard: how to reach the API, and the settings
    each session starts with."""
    transport = Transport(base_url=str(base_url), api_key=api_key)
    return OpenAILiveModel(transport, settings=settings, timeout=timeout, close_timeout=close_timeout)

"""Openai-realtime audio models: the Realtime standard as written, over a WebSocket. Async and
CLI-free.

A Realtime conversation is a session, held open by both sides, not a request and its answer: the
client sends events whenever it likes and the server does the same. So a model here isn't
model-stream's `Model`; it opens sessions.

    model = openai_realtime_model(base_url=..., api_key=..., settings={"model": ...})
    session = await model.connect()
    async with contextlib.aclosing(session), contextlib.aclosing(session.events()) as events:
        await session.append_audio(chunk)          # from another task, as the audio comes
        async for event in events:
            ...
    await model.aclose()

As a component:

    factory: otter_openai_realtime:openai_realtime_model
    config:
      base_url: https://api.openai.com/v1
      api_key: !secret OPENAI_API_KEY
      settings: {model: some-model, output_modalities: [text]}

It has three parts. The `Transport` opens a `Connection` through the SDK, which keeps auth and
errors; a connection sends and receives JSON, exactly as sent. `RealtimeSession` is one
conversation over a connection: a method for each common client event, and the server's events, read
by the models in events.py. `OpenAIRealtimeModel` joins them, with the settings each session starts
with. Providers build a model from these parts; the factory builds one that speaks the standard.

Playing audio is the caller's: over a WebSocket the server doesn't know what was heard. When the
user interrupts, stop playing and `truncate_item` to what was played, so the conversation holds only
that. Nothing reconnects: a new connection is a new session, with none of the conversation.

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
from openai.resources.realtime.realtime import AsyncRealtimeConnection
from openai.types.websocket_connection_options import WebSocketConnectionOptions
from pydantic import Field, HttpUrl, JsonValue, SecretStr, ValidationError
from websockets.exceptions import ConnectionClosed, ConnectionClosedOK

from otter_core.errors import OtterError
from otter_openai_realtime.config import JsonObject, laid_over
from otter_openai_realtime.events import EVENTS, RealtimeEvent

__all__ = [
    "Connection",
    "ConnectionOver",
    "OpenAIRealtimeError",
    "OpenAIRealtimeModel",
    "RealtimeSession",
    "Transport",
    "openai_realtime_model",
]

logger = logging.getLogger(__name__)

# The websockets library logs the handshake's headers at DEBUG, the API key among them: its logger
# here stays above that, whatever level the application logs at.
_websocket_logger = logging.getLogger(f"{__name__}.websocket")
_websocket_logger.setLevel(logging.INFO)


class OpenAIRealtimeError(OtterError):
    """The API refused the session or could not be reached, the connection was lost, or an event
    broke the standard."""


class ConnectionOver(OpenAIRealtimeError):
    """An event could not be sent: the connection is closed."""


# --- Transport ------------------------------------------------------------------------------


class Transport:
    """Opens connections to a Realtime API. Holds one SDK client, for its address and auth."""

    def __init__(self, *, base_url: str, api_key: SecretStr) -> None:
        self.base_url = base_url
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key.get_secret_value())

    async def connect(self, model: str) -> "Connection":
        """Open a connection for `model`, which the standard names in the address."""
        options = {"use_sdk_errors": True, "logger": _websocket_logger}
        try:
            connection = await self._client.realtime.connect(
                model=model, websocket_connection_options=cast(WebSocketConnectionOptions, options)
            ).enter()
        except openai.APIStatusError as exc:
            detail = _provider_message(exc.body) or exc.message
            raise OpenAIRealtimeError(f"{self.base_url}: HTTP {exc.status_code}: {detail}") from exc
        except openai.APIConnectionError as exc:
            raise OpenAIRealtimeError(f"cannot reach {self.base_url}: {exc}") from exc
        except openai.APIError as exc:
            raise OpenAIRealtimeError(f"{self.base_url}: {exc.message}") from exc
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

    def __init__(self, connection: AsyncRealtimeConnection, *, base_url: str) -> None:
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
            raise OpenAIRealtimeError(f"{self.base_url}: the connection was lost: {exc}") from exc
        try:
            event = json.loads(data)
        except ValueError as exc:
            raise OpenAIRealtimeError(f"{self.base_url}: sent something that isn't JSON") from exc
        if not isinstance(event, dict):
            raise OpenAIRealtimeError(f"{self.base_url}: sent an event that isn't a JSON object")
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("%s received: %s", self.base_url, _logged(event))
        return event

    async def aclose(self) -> None:
        await self._connection.close()


def _logged(event: JsonObject) -> str:
    """The event as JSON, its audio given as a size."""
    field = {"input_audio_buffer.append": "audio", "response.output_audio.delta": "delta"}.get(str(event.get("type")))
    audio = event.get(field) if field else None
    return json.dumps({**event, field: f"<{len(audio)} base64 characters>"} if field and isinstance(audio, str) else event)


# --- A session ------------------------------------------------------------------------------


class RealtimeSession:
    """One conversation, open until either side closes it. `OpenAIRealtimeModel.connect` starts one.

    Each method that sends a client event returns the event's id, which an `error` about it carries
    as `error.event_id`. They return once it is sent: what comes of it arrives in `events()`. Ids
    are made here unless an event given to `send` has its own.
    """

    def __init__(self, connection: Connection, *, received: list[JsonObject]) -> None:
        self._connection = connection
        self._received = received
        """Events read while the session started, still to be yielded."""
        self._number = 0
        self._reading = False

    async def events(self) -> AsyncGenerator[RealtimeEvent]:
        """The server's events in order, each once, from `session.created` on, until the session
        ends. Events of a type not known here are logged and skipped. An `error` is yielded like any
        other: the session usually carries on. A lost connection raises.

        One reader at a time. Closing the generator doesn't end the session, and the next one goes
        on from there; but keep reading, since a connection nobody reads is dropped in time."""
        if self._reading:
            raise OpenAIRealtimeError("the session's events are already being read: a session has one reader at a time")
        self._reading = True
        try:
            while (data := self._received.pop(0) if self._received else await self._connection.receive()) is not None:
                self._number += 1
                if (event := self._read(data)) is not None:
                    yield event
        finally:
            self._reading = False

    def _read(self, data: JsonObject) -> RealtimeEvent | None:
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
            raise OpenAIRealtimeError(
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
        """Change the session's settings: those given, the rest staying as they are."""
        return await self.send({"type": "session.update", "session": {**session, "type": "realtime"}})

    # Input audio

    async def append_audio(self, audio: bytes) -> str:
        """Add raw audio, in the session's input format, to the input buffer."""
        return await self.send({"type": "input_audio_buffer.append", "audio": base64.b64encode(audio).decode()})

    async def commit_audio(self) -> str:
        """Make the input buffer a user item. With turn detection on, the server does it."""
        return await self.send({"type": "input_audio_buffer.commit"})

    async def clear_audio(self) -> str:
        """Empty the input buffer."""
        return await self.send({"type": "input_audio_buffer.clear"})

    # The conversation

    async def create_item(self, item: JsonObject, previous_item_id: str | None = None) -> str:
        """Add an item (a message, a function's output), after `previous_item_id` or at the end. It
        doesn't make the model respond: `create_response` does."""
        event: JsonObject = {"type": "conversation.item.create", "item": item}
        if previous_item_id is not None:
            event["previous_item_id"] = previous_item_id
        return await self.send(event)

    async def truncate_item(self, item_id: str, audio_end_ms: int, content_index: int = 0) -> str:
        """Cut an assistant item's audio to the `audio_end_ms` that was played. The server removes
        its transcript."""
        return await self.send(
            {
                "type": "conversation.item.truncate",
                "item_id": item_id,
                "content_index": content_index,
                "audio_end_ms": audio_end_ms,
            }
        )

    async def delete_item(self, item_id: str) -> str:
        """Take an item out of the conversation."""
        return await self.send({"type": "conversation.item.delete", "item_id": item_id})

    # Responses

    async def create_response(self, response: JsonObject | None = None) -> str:
        """Have the model respond, with settings of this response's own if given. With turn
        detection on, the server does it after each of the user's turns."""
        return await self.send({"type": "response.create", **({"response": response} if response else {})})

    async def cancel_response(self, response_id: str | None = None) -> str:
        """Stop the response in progress, or the one named. It still ends with `response.done`."""
        event: JsonObject = {"type": "response.cancel"}
        if response_id is not None:
            event["response_id"] = response_id
        return await self.send(event)

    async def aclose(self) -> None:
        """Close the connection, which ends the session. `events()` then ends."""
        await self._connection.aclose()


# --- The model ------------------------------------------------------------------------------


class OpenAIRealtimeModel:
    """A model over openai-realtime: each `connect` starts a session of its own. `settings` are the
    session's, as the standard writes them; `timeout` is how long starting one may take."""

    def __init__(self, transport: Transport, *, settings: Mapping[str, JsonValue], timeout: float = 30) -> None:
        _check(settings)
        self._transport = transport
        self._settings = dict(settings)
        self._timeout = timeout

    async def connect(self, session: JsonObject | None = None) -> RealtimeSession:
        """Start a session with the model's settings and `session` laid over them (objects are
        merged), and return it once the server has taken them. What the server refuses raises."""
        settings = laid_over(self._settings, session or {})
        model = _check(settings)
        base_url = self._transport.base_url
        try:
            async with asyncio.timeout(self._timeout):
                connection = await self._transport.connect(model)
                try:
                    return await _started(connection, {key: value for key, value in settings.items() if key != "model"})
                except BaseException:
                    await connection.aclose()
                    raise
        except TimeoutError as exc:
            raise OpenAIRealtimeError(f"{base_url}: the session didn't start within {self._timeout:g} seconds") from exc

    async def aclose(self) -> None:
        """Close the transport. Sessions already started are their holders' to close."""
        await self._transport.aclose()


async def _started(connection: Connection, settings: JsonObject) -> RealtimeSession:
    """The session, once the server has greeted it and taken its settings."""
    received: list[JsonObject] = []
    session = RealtimeSession(connection, received=received)
    for awaited in ("session.created", "session.updated"):
        if awaited == "session.updated":
            # A server that has already closed the connection may have said why: that is read below.
            with contextlib.suppress(ConnectionOver):
                await session.update(settings)
        while True:
            event = await connection.receive()
            if event is None:
                raise OpenAIRealtimeError(f"{connection.base_url}: closed the connection before {awaited}")
            if event.get("type") == "error":
                raise OpenAIRealtimeError(f"{connection.base_url}: {_provider_message(event) or json.dumps(event)}")
            received.append(event)
            if event.get("type") == awaited:
                break
    return session


def _check(settings: Mapping[str, JsonValue]) -> str:
    """The settings' model; refuses settings that no session can start with."""
    if "type" in settings:
        raise OpenAIRealtimeError("settings can't set type: these sessions are always of type realtime")
    model = settings.get("model")
    if not isinstance(model, str) or not model:
        raise OpenAIRealtimeError("settings need a model: the provider's model identifier")
    return model


def openai_realtime_model(
    base_url: Annotated[HttpUrl, Field(description="Base URL of the API, as http(s): /realtime is added to it.")],
    api_key: Annotated[SecretStr, Field(description="API key; give it with !secret NAME.")],
    settings: Annotated[
        dict[str, JsonValue],
        Field(description="The session as JSON, sent as given: model (required), instructions, tools, audio, ..."),
    ],
    timeout: Annotated[float, Field(gt=0, description="How long starting a session may take, in seconds.")] = 30,
) -> OpenAIRealtimeModel:
    """An openai-realtime model that speaks the standard: how to reach the API, and the settings
    each session starts with."""
    return OpenAIRealtimeModel(Transport(base_url=str(base_url), api_key=api_key), settings=settings, timeout=timeout)

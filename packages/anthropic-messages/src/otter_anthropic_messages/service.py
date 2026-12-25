"""Anthropic-messages models: the Messages standard as written, for any compatible API. Async and
CLI-free.

A model meets model-stream's `Model`: the neutral conversation goes in, neutral events come out.

    model = anthropic_messages_model(base_url=..., api_key=..., settings={"model": ..., "max_tokens": ...})
    async with contextlib.aclosing(model(system_message=..., messages=..., tools=...)) as events:
        async for event in events:
            ...
    await model.aclose()

As a component:

    factory: otter_anthropic_messages:anthropic_messages_model
    config:
      base_url: https://api.example.com
      api_key: !secret EXAMPLE_API_KEY
      settings: {model: some-model, max_tokens: 4096}

It has three parts. The `Transport` sends a request's JSON through the SDK and yields each streamed
event as JSON, exactly as sent; the SDK keeps auth, retries, timeouts and errors. The standard
conversion turns the neutral conversation into the request, and the events into neutral events.
`AnthropicMessagesModel` joins them, with the origin it tags reasoning with: a turn's signed or
redacted thinking goes back only to the same origin. Providers build a model from these parts; the
factory builds one that speaks the standard.

At DEBUG the transport logs each request body and each event as sent; never the key.
"""

import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import aclosing
from typing import Annotated, cast

import anthropic
import httpx2
from anthropic import AsyncAnthropic
from anthropic.types import MessageParam
from pydantic import BaseModel, Field, HttpUrl, JsonValue, SecretStr, ValidationError

from otter_anthropic_messages.config import OWN_FIELDS, REQUIRED_FIELDS, JsonObject
from otter_anthropic_messages.events import (
    BlockDelta,
    BlockStart,
    EventUsage,
    InputJsonDelta,
    MessageDelta,
    MessageStart,
    RedactedThinkingStart,
    SignatureDelta,
    TextDelta,
    TextStart,
    ThinkingDelta,
    ThinkingStart,
    ToolUseStart,
)
from otter_core.errors import OtterError
from otter_model_stream.conversation import AssistantMessage, ReasoningBlock, TextBlock, ToolMessage, UserMessage
from otter_model_stream.events import FinishReason, StreamEvent, Usage
from otter_model_stream.service import ConversationMessage, ModelStreamError, Turn
from otter_tools.config import Tool
from otter_tools.conversation import ToolCallBlock

__all__ = ["AnthropicMessagesError", "AnthropicMessagesModel", "Transport", "anthropic_messages_model"]

logger = logging.getLogger(__name__)

FINISH: dict[str, FinishReason] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "refusal": "refusal",
}


class AnthropicMessagesError(OtterError):
    """The API rejected the request, failed mid-stream or could not be reached, sent an event that
    breaks the standard, or the conversation can't be expressed in it."""


# --- Transport ----------------------------------------------------------------------------


class Transport:
    """Sends a request's JSON to a Messages-compatible API and yields each streamed event as JSON,
    exactly as sent. Holds one SDK client, reused until `aclose()`."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: SecretStr,
        timeout: float = 60,
        max_retries: int = 2,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url
        self._client = AsyncAnthropic(
            base_url=base_url,
            api_key=api_key.get_secret_value(),
            timeout=timeout,
            max_retries=max_retries,
            http_client=http_client,
        )

    async def stream(self, body: JsonObject) -> AsyncGenerator[JsonObject]:
        """Send `body` as the request (`stream` is always on) and yield each event as sent."""
        rest = {key: value for key, value in body.items() if key not in ("model", "max_tokens", "messages", "stream")}
        logger.debug("%s request: %s", self.base_url, json.dumps(body))
        try:
            response = await self._client.messages.create(
                model=cast(str, body["model"]),
                max_tokens=cast(int, body["max_tokens"]),
                messages=cast(list[MessageParam], body.get("messages", [])),
                stream=True,
                extra_body=rest or None,
            )
            async with response:
                async for event in response:
                    data = cast(JsonObject, event.to_dict(mode="json", warnings=False))
                    logger.debug("%s event: %s", self.base_url, json.dumps(data))
                    yield data
        except anthropic.APIStatusError as exc:
            detail = _provider_message(exc.body) or exc.message
            raise AnthropicMessagesError(f"{self.base_url}: HTTP {exc.status_code}: {detail}") from exc
        except anthropic.APIConnectionError as exc:
            raise AnthropicMessagesError(f"cannot reach {self.base_url}: {exc}") from exc
        except anthropic.APIError as exc:
            raise AnthropicMessagesError(f"{self.base_url}: {exc.message}") from exc

    async def aclose(self) -> None:
        """Close the SDK client and its connections."""
        await self._client.close()


def _provider_message(body: object) -> str | None:
    """The provider's own error text: `{"type": "error", "error": {"message": ...}}`, or plain text."""
    if isinstance(body, dict):
        error = body.get("error", body)
        message = error.get("message") if isinstance(error, dict) else None
        return message if isinstance(message, str) and message else None
    return body.strip() or None if isinstance(body, str) else None


# --- The model ----------------------------------------------------------------------------


class AnthropicMessagesModel:
    """A model over anthropic-messages: each call streams one turn. `settings` are the rest of the
    request; `origin` tags the reasoning it produces, and only reasoning from the same origin goes
    back."""

    def __init__(self, transport: Transport, *, settings: Mapping[str, JsonValue], origin: str) -> None:
        if missing := [name for name in REQUIRED_FIELDS if settings.get(name) in (None, "")]:
            raise AnthropicMessagesError(f"settings need {', '.join(missing)}")
        if taken := [name for name in OWN_FIELDS if name in settings]:
            raise AnthropicMessagesError(f"settings can't set {', '.join(taken)}: the call gives them")
        self._transport = transport
        self._settings = dict(settings)
        self._origin = origin

    async def __call__(
        self,
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[Tool] = (),
    ) -> AsyncGenerator[StreamEvent]:
        """Stream one turn: `system_message` as the system prompt unless it is None (an empty string
        is sent as it is), then `messages` as given, even none. Yields text, reasoning and tool-call
        deltas as they arrive, then the turn's AssistantMessageEvent."""
        try:
            body = request(self._settings, system_message, messages, tools, origin=self._origin)
        except ValueError as exc:
            raise AnthropicMessagesError(f"{self._transport.base_url}: {exc}") from exc
        async with aclosing(self._transport.stream(body)) as stream:
            async with aclosing(events(stream, origin=self._origin, base_url=self._transport.base_url)) as neutral:
                async for event in neutral:
                    yield event

    async def aclose(self) -> None:
        """Close the transport, and with it its SDK client."""
        await self._transport.aclose()


def anthropic_messages_model(
    base_url: Annotated[HttpUrl, Field(description="Base URL of the Messages-compatible API.")],
    api_key: Annotated[SecretStr, Field(description="API key; give it with !secret NAME.")],
    settings: Annotated[
        dict[str, JsonValue],
        Field(description="The rest of the request as JSON, sent as given: model and max_tokens (required), ..."),
    ],
    origin: Annotated[
        str | None,
        Field(min_length=1, description="Tags the reasoning it produces; defaults to <base_url>/anthropic-messages."),
    ] = None,
    timeout: Annotated[float, Field(gt=0, description="Request timeout in seconds.")] = 60,
    max_retries: Annotated[int, Field(ge=0, description="Retries on connection errors, 429 and 5xx.")] = 2,
) -> AnthropicMessagesModel:
    """An anthropic-messages model that speaks the standard: how to reach the API, and the settings
    sent on every call."""
    url = str(base_url)
    transport = Transport(base_url=url, api_key=api_key, timeout=timeout, max_retries=max_retries)
    return AnthropicMessagesModel(transport, settings=settings, origin=origin or f"{url.rstrip('/')}/anthropic-messages")


# --- The standard conversion: the request ---------------------------------------------------


def request(
    settings: Mapping[str, JsonValue],
    system_message: str | None,
    messages: Sequence[ConversationMessage],
    tools: Sequence[Tool],
    *,
    origin: str,
) -> JsonObject:
    """The request: the settings, then the system prompt, conversation and tools. Consecutive tool
    results go back together in one user message, as the standard asks. Raises ValueError for a
    conversation the standard can't express."""
    body: JsonObject = dict(settings)
    if system_message is not None:
        body["system"] = system_message
    body["messages"] = _messages(messages, origin)
    body["stream"] = True
    if tools:
        body["tools"] = [_tool(tool) for tool in tools]
    return body


def _messages(messages: Sequence[ConversationMessage], origin: str) -> list[JsonValue]:
    converted: list[JsonValue] = []
    results: list[JsonValue] = []
    for message in messages:
        if isinstance(message, ToolMessage):
            result: JsonObject = {"type": "tool_result", "tool_use_id": message.tool_call_id, "content": message.content}
            if message.is_error is not None:
                result["is_error"] = message.is_error
            results.append(result)
            continue
        if results:
            converted.append({"role": "user", "content": results})
            results = []
        if isinstance(message, UserMessage):
            converted.append({"role": "user", "content": message.content})
        elif blocks := _blocks(message, origin):
            converted.append({"role": "assistant", "content": blocks})
    if results:
        converted.append({"role": "user", "content": results})
    return converted


def _blocks(message: AssistantMessage, origin: str) -> list[JsonValue]:
    """The assistant's blocks. Thinking goes back only from this origin and only signed or redacted,
    as the standard needs; anything else is dropped, and a message left empty is left out."""
    blocks: list[JsonValue] = []
    for block in message.blocks():
        match block:
            case TextBlock(text=text):
                blocks.append({"type": "text", "text": text})
            case ReasoningBlock() if block.origin == origin:
                if block.encrypted is not None:
                    blocks.append({"type": "redacted_thinking", "data": block.encrypted})
                elif block.signature is not None:
                    blocks.append({"type": "thinking", "thinking": block.text, "signature": block.signature})
            case ToolCallBlock():
                blocks.append({"type": "tool_use", "id": block.id, "name": block.name, "input": _input(block)})
    return blocks


def _input(call: ToolCallBlock) -> JsonValue:
    if isinstance(call.arguments, dict):
        return call.arguments
    try:
        parsed: JsonValue = json.loads(call.arguments or "{}")
    except ValueError as exc:
        raise ValueError(f"tool call {call.id!r}: arguments are not valid JSON, which anthropic-messages needs") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"tool call {call.id!r}: arguments must be a JSON object for anthropic-messages")
    return parsed


def _tool(tool: Tool) -> JsonObject:
    fields: JsonObject = {"name": tool.name}
    if tool.description is not None:
        fields["description"] = tool.description
    fields["input_schema"] = tool.parameters if tool.parameters is not None else {"type": "object", "properties": {}}
    if tool.strict is not None:
        fields["strict"] = tool.strict
    return fields


# --- The standard conversion: the stream ------------------------------------------------------


async def events(stream: AsyncIterator[JsonObject], *, origin: str, base_url: str) -> AsyncGenerator[StreamEvent]:
    """The events as neutral events: deltas as they come, then the turn's AssistantMessageEvent.
    Event and delta types the standard conversion doesn't know are skipped; a content block it
    doesn't know is refused, since leaving it out would change what the turn said."""
    turn = Turn(origin)
    usage: dict[str, int] = {}
    stop: str | None = None
    arguments: dict[int, str] = {}
    number = 0
    async for data in stream:
        number += 1
        event: StreamEvent | None = None
        match data.get("type"):
            case "message_start":
                _merge(usage, _read(MessageStart, data, number, base_url).message.usage)
            case "message_delta":
                delta = _read(MessageDelta, data, number, base_url)
                stop = delta.delta.stop_reason or stop
                _merge(usage, delta.usage)
            case "content_block_start":
                event = _start(turn, _read(BlockStart, data, number, base_url), arguments, number, base_url)
            case "content_block_delta":
                event = _delta(turn, _read(BlockDelta, data, number, base_url), arguments, number, base_url)
        if event is not None:
            yield event
    try:
        for index, text in arguments.items():
            turn.draft(index, "tool_call").arguments = _parsed(text, index)
        yield turn.event(
            reason=FINISH.get(stop or "", "other"), provider_reason=stop, usage=_usage(usage) if usage else None
        )
    except (ModelStreamError, ValueError) as exc:
        raise AnthropicMessagesError(f"{base_url}: {exc}") from exc


def _start(turn: Turn, start: BlockStart, arguments: dict[int, str], number: int, base_url: str) -> StreamEvent | None:
    block, index = start.content_block, start.index
    match block.get("type"):
        case "text":
            turn.draft(index, "text")
            return turn.text(index, _read(TextStart, block, number, base_url, at="content_block").text)
        case "thinking":
            thinking = _read(ThinkingStart, block, number, base_url, at="content_block")
            turn.draft(index, "reasoning").signature = thinking.signature or None
            return turn.reasoning(index, thinking.thinking)
        case "redacted_thinking":
            turn.draft(index, "reasoning").encrypted = _read(RedactedThinkingStart, block, number, base_url, at="content_block").data
            return None
        case "tool_use":
            tool = _read(ToolUseStart, block, number, base_url, at="content_block")
            arguments[index] = ""
            return turn.call(index, id=tool.id, name=tool.name)
        case other:
            raise AnthropicMessagesError(
                f"{base_url}: event {number}: the reply has a {other} block, which this package doesn't support"
            )


def _delta(turn: Turn, delta: BlockDelta, arguments: dict[int, str], number: int, base_url: str) -> StreamEvent | None:
    fields, index = delta.delta, delta.index
    match fields.get("type"):
        case "text_delta":
            return turn.text(index, _read(TextDelta, fields, number, base_url, at="delta").text)
        case "thinking_delta":
            return turn.reasoning(index, _read(ThinkingDelta, fields, number, base_url, at="delta").thinking)
        case "signature_delta":
            draft = turn.draft(index, "reasoning")
            draft.signature = (draft.signature or "") + _read(SignatureDelta, fields, number, base_url, at="delta").signature
            return None
        case "input_json_delta":
            piece = _read(InputJsonDelta, fields, number, base_url, at="delta").partial_json
            arguments[index] = arguments.get(index, "") + piece
            return turn.call(index, arguments=piece)
        case _:
            return None


def _parsed(text: str, index: int) -> dict[str, JsonValue]:
    """A call's input: its streamed JSON text, parsed; no text is no input."""
    try:
        parsed: JsonValue = json.loads(text or "{}")
    except ValueError as exc:
        raise ValueError(f"the tool call in block {index} has input that is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"the tool call in block {index} has input that is not a JSON object")
    return parsed


def _read[T: BaseModel](model: type[T], data: Mapping[str, JsonValue], number: int, base_url: str, at: str = "") -> T:
    """`data` read as `model`; a failure names the event, and the field from the event's top (`at`
    is where `data` sits in the event)."""
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        error = exc.errors()[0]
        where = ".".join([at, *(str(part) for part in error["loc"])] if at else [str(part) for part in error["loc"]])
        raise AnthropicMessagesError(f"{base_url}: event {number}: {where}: {error['msg']}") from exc


def _merge(usage: dict[str, int], update: EventUsage | None) -> None:
    """Usage as the stream gives it: message_start has the input, message_delta updates the rest."""
    if update is not None:
        for key, value in update.model_dump(exclude_none=True).items():
            if isinstance(value, int):
                usage[key] = value


def _usage(usage: dict[str, int]) -> Usage:
    """The neutral usage: the input counts the whole prompt, cached or not."""
    read = usage.get("cache_read_input_tokens")
    written = usage.get("cache_creation_input_tokens")
    return Usage(
        input_tokens=usage.get("input_tokens", 0) + (read or 0) + (written or 0),
        output_tokens=usage.get("output_tokens", 0),
        cache_read_tokens=read,
        cache_write_tokens=written,
    )

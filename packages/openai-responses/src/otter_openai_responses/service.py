"""Openai-responses models: the Responses standard as written, stateless. Async and CLI-free.

A model meets model-stream's `Model`: the neutral conversation goes in, neutral events come out.

    model = openai_responses_model(base_url=..., api_key=..., settings={"model": ...})
    async with contextlib.aclosing(model(system_message=..., messages=..., tools=...)) as events:
        async for event in events:
            ...
    await model.aclose()

As a component:

    factory: otter_openai_responses:openai_responses_model
    config:
      base_url: https://api.openai.com/v1
      api_key: !secret OPENAI_API_KEY
      settings: {model: some-model, reasoning: {effort: low}}

It has three parts. The `Transport` sends a request's JSON through the SDK and yields each streamed
event as JSON, exactly as sent; the SDK keeps auth, retries, timeouts and errors. The standard
conversion turns the neutral conversation into the request, and the events into neutral events.
`OpenAIResponsesModel` joins them, with the origin it tags reasoning with: a turn's reasoning item
(its id and encrypted content) goes back only to the same origin. Every request is stateless: the
API stores nothing, and the whole conversation is sent each time. Providers build a model from
these parts; the factory builds one that speaks the standard.

At DEBUG the transport logs each request body and each event as sent; never the key.
"""

import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import aclosing
from typing import Annotated, cast

import httpx2
import openai
from openai import AsyncOpenAI
from openai.types.responses import ResponseInputParam
from pydantic import BaseModel, Field, HttpUrl, JsonValue, SecretStr, ValidationError

from otter_core.errors import OtterError
from otter_model_stream.conversation import AssistantMessage, ReasoningBlock, TextBlock, ToolMessage, UserMessage
from otter_model_stream.events import FinishReason, StreamEvent, Usage
from otter_model_stream.service import ConversationMessage, ModelStreamError, Turn
from otter_openai_responses.config import INCLUDE, OWN_FIELDS, JsonObject
from otter_openai_responses.events import (
    Delta,
    ErrorEvent,
    FunctionCallItem,
    ItemEvent,
    MessageItem,
    ReasoningItem,
    ResponseEvent,
    ResponseUsage,
)
from otter_tools.config import Tool
from otter_tools.conversation import ToolCallBlock

__all__ = ["OpenAIResponsesError", "OpenAIResponsesModel", "Transport", "openai_responses_model"]

logger = logging.getLogger(__name__)

INCOMPLETE: dict[str, FinishReason] = {
    "max_output_tokens": "length",
    "content_filter": "refusal",
}


class OpenAIResponsesError(OtterError):
    """The API rejected the request, failed mid-stream or could not be reached, or sent an event
    that breaks the standard."""


# --- Transport ----------------------------------------------------------------------------


class Transport:
    """Sends a request's JSON to a Responses API and yields each streamed event as JSON, exactly as
    sent. Holds one SDK client, reused until `aclose()`."""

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
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key.get_secret_value(),
            timeout=timeout,
            max_retries=max_retries,
            http_client=http_client,
        )

    async def stream(self, body: JsonObject) -> AsyncGenerator[JsonObject]:
        """Send `body` as the request (`stream` is always on) and yield each event as sent."""
        rest = {key: value for key, value in body.items() if key not in ("model", "input", "stream")}
        logger.debug("%s request: %s", self.base_url, json.dumps(body))
        try:
            response = await self._client.responses.create(
                model=cast(str, body["model"]),
                input=cast(ResponseInputParam, body.get("input", [])),
                stream=True,
                extra_body=rest or None,
            )
            async with response:
                async for event in response:
                    data = cast(JsonObject, event.to_dict(mode="json", warnings=False))
                    logger.debug("%s event: %s", self.base_url, json.dumps(data))
                    yield data
        except openai.APIStatusError as exc:
            detail = _provider_message(exc.body) or exc.message
            raise OpenAIResponsesError(f"{self.base_url}: HTTP {exc.status_code}: {detail}") from exc
        except openai.APIConnectionError as exc:
            raise OpenAIResponsesError(f"cannot reach {self.base_url}: {exc}") from exc
        except openai.APIError as exc:
            raise OpenAIResponsesError(f"{self.base_url}: {exc.message}") from exc

    async def aclose(self) -> None:
        """Close the SDK client and its connections."""
        await self._client.close()


def _provider_message(body: object) -> str | None:
    """The API's own error text from an SDK error body, if it has one.

    The SDK unwraps `{"error": {...}}` into `{"message": ...}`, and keeps a non-JSON body as text.
    """
    if isinstance(body, dict):
        error = body.get("error", body)
        message = error.get("message") if isinstance(error, dict) else None
        return message if isinstance(message, str) and message else None
    return body.strip() or None if isinstance(body, str) else None


# --- The model ----------------------------------------------------------------------------


class OpenAIResponsesModel:
    """A model over openai-responses: each call streams one turn. `settings` are the rest of the
    request; `origin` tags the reasoning it produces, and only reasoning from the same origin goes
    back."""

    def __init__(self, transport: Transport, *, settings: Mapping[str, JsonValue], origin: str) -> None:
        model = settings.get("model")
        if not isinstance(model, str) or not model:
            raise OpenAIResponsesError("settings need a model: the provider's model identifier")
        if taken := [name for name in OWN_FIELDS if name in settings]:
            raise OpenAIResponsesError(f"settings can't set {', '.join(taken)}: the call gives them")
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
        """Stream one turn: `system_message` as the instructions unless it is None (an empty string
        is sent as it is), then `messages` as input items, even none. Yields text, reasoning and
        tool-call deltas as they arrive, then the turn's AssistantMessageEvent."""
        body = request(self._settings, system_message, messages, tools, origin=self._origin)
        async with aclosing(self._transport.stream(body)) as stream:
            async with aclosing(events(stream, origin=self._origin, base_url=self._transport.base_url)) as neutral:
                async for event in neutral:
                    yield event

    async def aclose(self) -> None:
        """Close the transport, and with it its SDK client."""
        await self._transport.aclose()


def openai_responses_model(
    base_url: Annotated[HttpUrl, Field(description="Base URL of the Responses API.")],
    api_key: Annotated[SecretStr, Field(description="API key; give it with !secret NAME.")],
    settings: Annotated[
        dict[str, JsonValue],
        Field(description="The rest of the request as JSON, sent as given: model (required), reasoning, ..."),
    ],
    origin: Annotated[
        str | None,
        Field(min_length=1, description="Tags the reasoning it produces; defaults to <base_url>/openai-responses."),
    ] = None,
    timeout: Annotated[float, Field(gt=0, description="Request timeout in seconds.")] = 60,
    max_retries: Annotated[int, Field(ge=0, description="Retries on connection errors, 429 and 5xx.")] = 2,
) -> OpenAIResponsesModel:
    """An openai-responses model that speaks the standard: how to reach the API, and the settings
    sent on every call."""
    url = str(base_url)
    transport = Transport(base_url=url, api_key=api_key, timeout=timeout, max_retries=max_retries)
    return OpenAIResponsesModel(transport, settings=settings, origin=origin or f"{url.rstrip('/')}/openai-responses")


# --- The standard conversion: the request ---------------------------------------------------


def request(
    settings: Mapping[str, JsonValue],
    system_message: str | None,
    messages: Sequence[ConversationMessage],
    tools: Sequence[Tool],
    *,
    origin: str,
) -> JsonObject:
    """The request: the settings, then the instructions, input items and tools, stateless."""
    body: JsonObject = dict(settings)
    if system_message is not None:
        body["instructions"] = system_message
    body["input"] = _items(messages, origin)
    if tools:
        body["tools"] = [_tool(tool) for tool in tools]
    body.update({"store": False, "include": list(INCLUDE), "stream": True})
    return body


def _items(messages: Sequence[ConversationMessage], origin: str) -> list[JsonValue]:
    """The conversation as input items, each block of an assistant message in the order the model
    produced it. Reasoning goes back only from this origin, with its id."""
    items: list[JsonValue] = []
    for message in messages:
        match message:
            case UserMessage():
                items.append({"type": "message", "role": "user", "content": message.content})
            case ToolMessage():
                output = f"Error: {message.content}" if message.is_error else message.content
                items.append({"type": "function_call_output", "call_id": message.tool_call_id, "output": output})
            case AssistantMessage():
                items.extend(_assistant_items(message, origin))
    return items


def _assistant_items(message: AssistantMessage, origin: str) -> list[JsonValue]:
    items: list[JsonValue] = []
    for block in message.blocks():
        match block:
            case TextBlock(text=text):
                items.append({"type": "message", "role": "assistant", "content": text})
            case ReasoningBlock() if block.origin == origin and block.id is not None:
                reasoning: JsonObject = {
                    "type": "reasoning",
                    "id": block.id,
                    "summary": [{"type": "summary_text", "text": block.text}] if block.text else [],
                }
                if block.encrypted is not None:
                    reasoning["encrypted_content"] = block.encrypted
                items.append(reasoning)
            case ToolCallBlock():
                arguments = block.arguments if isinstance(block.arguments, str) else json.dumps(block.arguments, ensure_ascii=False)
                items.append({"type": "function_call", "call_id": block.id, "name": block.name, "arguments": arguments})
    return items


def _tool(tool: Tool) -> JsonObject:
    """A function tool. Unset `strict` is sent as false: the API's own default (true) needs a schema
    written for it, and every other protocol leaves it off."""
    fields: JsonObject = {"type": "function", "name": tool.name}
    if tool.description is not None:
        fields["description"] = tool.description
    fields["parameters"] = tool.parameters if tool.parameters is not None else {"type": "object", "properties": {}}
    fields["strict"] = tool.strict if tool.strict is not None else False
    return fields


# --- The standard conversion: the stream ------------------------------------------------------


async def events(stream: AsyncIterator[JsonObject], *, origin: str, base_url: str) -> AsyncGenerator[StreamEvent]:
    """The events as neutral events: deltas as they come, then the turn's AssistantMessageEvent.
    Event types the conversion doesn't know are skipped, and so are items of the API's own tools.
    A completed turn ends for its tool calls if it made any."""
    turn = Turn(origin)
    summaries: dict[int, int] = {}
    end: ResponseEvent | None = None
    number = 0
    async for data in stream:
        number += 1
        event: StreamEvent | None = None
        match data.get("type"):
            case "response.output_item.added":
                event = _added(turn, _read(ItemEvent, data, number, base_url), number, base_url)
            case "response.output_item.done":
                _done(turn, _read(ItemEvent, data, number, base_url), number, base_url)
            case "response.output_text.delta":
                delta = _read(Delta, data, number, base_url)
                event = turn.text(delta.output_index, delta.delta)
            case "response.reasoning_summary_text.delta" | "response.reasoning_text.delta":
                delta = _read(Delta, data, number, base_url)
                event = turn.reasoning(delta.output_index, _separated(turn, summaries, delta))
            case "response.function_call_arguments.delta":
                delta = _read(Delta, data, number, base_url)
                event = turn.call(delta.output_index, arguments=delta.delta)
            case "response.completed" | "response.incomplete":
                end = _read(ResponseEvent, data, number, base_url)
            case "response.failed":
                error = _read(ResponseEvent, data, number, base_url).response.error
                detail = f"{error.code}: {error.message}" if error is not None else "the response failed"
                raise OpenAIResponsesError(f"{base_url}: {detail}")
            case "error":
                failure = _read(ErrorEvent, data, number, base_url)
                raise OpenAIResponsesError(f"{base_url}: {failure.code + ': ' if failure.code else ''}{failure.message}")
        if event is not None:
            yield event
    response = end.response if end is not None else None
    status = response.status if response is not None else None
    incomplete = response.incomplete_details.reason if response is not None and response.incomplete_details else None
    reason: FinishReason
    if status == "completed":
        reason = "tool_calls" if turn.calls() else "stop"
    else:
        reason = INCOMPLETE.get(incomplete or "", "other")
    usage = response.usage if response is not None else None
    try:
        yield turn.event(reason=reason, provider_reason=incomplete or status, usage=_usage(usage) if usage else None)
    except ModelStreamError as exc:
        raise OpenAIResponsesError(f"{base_url}: {exc}") from exc


def _added(turn: Turn, added: ItemEvent, number: int, base_url: str) -> StreamEvent | None:
    index, kind = added.output_index, added.item.get("type")
    match kind:
        case "message":
            turn.draft(index, "text")
        case "reasoning":
            turn.draft(index, "reasoning")
        case "function_call":
            call = _read(FunctionCallItem, added.item, number, base_url, at="item")
            return turn.call(index, id=call.call_id, name=call.name, arguments=call.arguments)
    return None


def _done(turn: Turn, done: ItemEvent, number: int, base_url: str) -> None:
    """The finished item says what it is in full: it settles what its deltas built."""
    index, kind = done.output_index, done.item.get("type")
    match kind:
        case "message":
            message = _read(MessageItem, done.item, number, base_url, at="item")
            turn.draft(index, "text").text = "".join(part.text or "" for part in message.content if part.type == "output_text")
        case "reasoning":
            item = _read(ReasoningItem, done.item, number, base_url, at="item")
            draft = turn.draft(index, "reasoning")
            draft.text = "\n\n".join(part.text or "" for part in item.summary or item.content or [])
            draft.id, draft.encrypted = item.id, item.encrypted_content
        case "function_call":
            call = _read(FunctionCallItem, done.item, number, base_url, at="item")
            draft = turn.draft(index, "tool_call")
            draft.call_id, draft.name, draft.arguments = call.call_id, call.name, call.arguments


def _separated(turn: Turn, summaries: dict[int, int], delta: Delta) -> str:
    """A reasoning delta, with a paragraph break where a new summary part begins."""
    part = delta.summary_index or 0
    begun = summaries.setdefault(delta.output_index, part)
    if part != begun:
        summaries[delta.output_index] = part
        if turn.draft(delta.output_index, "reasoning").text:
            return f"\n\n{delta.delta}"
    return delta.delta


def _read[T: BaseModel](model: type[T], data: Mapping[str, JsonValue], number: int, base_url: str, at: str = "") -> T:
    """`data` read as `model`; a failure names the event, and the field from the event's top (`at`
    is where `data` sits in the event)."""
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        error = exc.errors()[0]
        where = ".".join([at, *(str(part) for part in error["loc"])] if at else [str(part) for part in error["loc"]])
        raise OpenAIResponsesError(f"{base_url}: event {number}: {where}: {error['msg']}") from exc


def _usage(usage: ResponseUsage) -> Usage:
    """The API's counts; a count it left out (cache writes are newer than the rest) is None."""
    given, produced = usage.input_tokens_details, usage.output_tokens_details
    return Usage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=given.cached_tokens if given is not None else None,
        cache_write_tokens=given.cache_write_tokens if given is not None else None,
        reasoning_tokens=produced.reasoning_tokens if produced is not None else None,
    )

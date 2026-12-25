"""Chat-completions models: the standard as written, for any OpenAI-compatible API. Async and CLI-free.

A model meets model-stream's `Model`: the neutral conversation goes in, neutral events come out.

    model = chat_completions_model(base_url=..., api_key=..., settings={"model": ..., ...})
    async with contextlib.aclosing(model(system_message=..., messages=..., tools=...)) as events:
        async for event in events:
            ...
    await model.aclose()

As a component:

    factory: otter_chat_completions:chat_completions_model
    config:
      base_url: https://api.example.com/v1
      api_key: !secret EXAMPLE_API_KEY
      settings: {model: some-model, max_tokens: 4096}

It has three parts. The `Transport` sends a request's JSON through the SDK and yields each streamed
chunk as JSON, exactly as sent; the SDK keeps auth, retries, timeouts and errors. The standard
conversion turns the neutral conversation into the request, and the chunks into neutral events.
`ChatCompletionsModel` joins them, with the dialect a provider gives (config.py) and the origin it
tags reasoning with. Providers build a model from these parts; the factory builds one that speaks
the standard.

At DEBUG the transport logs each request body and each chunk as sent; never the key.
"""

import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import aclosing
from typing import Annotated, cast

import httpx2
import openai
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, Field, HttpUrl, JsonValue, SecretStr, ValidationError

from otter_chat_completions.config import OWN_FIELDS, STANDARD, ChatDialect, JsonObject
from otter_chat_completions.events import Chunk, ChunkUsage
from otter_core.errors import OtterError
from otter_model_stream.conversation import AssistantMessage, ReasoningBlock, TextBlock, ToolMessage, UserMessage
from otter_model_stream.events import FinishReason, StreamEvent, Usage
from otter_model_stream.service import ConversationMessage, ModelStreamError, Turn
from otter_tools.config import Tool
from otter_tools.conversation import ToolCallBlock

__all__ = ["ChatCompletionsError", "ChatCompletionsModel", "Transport", "chat_completions_model"]

logger = logging.getLogger(__name__)

FINISH: dict[str, FinishReason] = {
    "stop": "stop",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "length": "length",
    "content_filter": "refusal",
}

# Where each part of a turn goes: reasoning, then text, then the tool calls by their index.
_REASONING, _TEXT, _CALLS = 0, 1, 2


class ChatCompletionsError(OtterError):
    """The API rejected the request, failed mid-stream or could not be reached, or sent a chunk
    that breaks the standard."""


# --- Transport ----------------------------------------------------------------------------


class Transport:
    """Sends a request's JSON to an OpenAI-compatible API and yields each streamed chunk as JSON,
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
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key.get_secret_value(),
            timeout=timeout,
            max_retries=max_retries,
            http_client=http_client,
        )

    async def stream(self, body: JsonObject) -> AsyncGenerator[JsonObject]:
        """Send `body` as the request (`stream` is always on) and yield each chunk as sent."""
        rest = {key: value for key, value in body.items() if key not in ("model", "messages", "stream")}
        logger.debug("%s request: %s", self.base_url, json.dumps(body))
        try:
            response = await self._client.chat.completions.create(
                model=cast(str, body["model"]),
                messages=cast(list[ChatCompletionMessageParam], body.get("messages", [])),
                stream=True,
                extra_body=rest or None,
            )
            async with response:
                async for chunk in response:
                    data = cast(JsonObject, chunk.to_dict(mode="json", warnings=False))
                    logger.debug("%s chunk: %s", self.base_url, json.dumps(data))
                    yield data
        except openai.APIStatusError as exc:
            detail = _provider_message(exc.body) or exc.message
            raise ChatCompletionsError(f"{self.base_url}: HTTP {exc.status_code}: {detail}") from exc
        except openai.APIConnectionError as exc:
            raise ChatCompletionsError(f"cannot reach {self.base_url}: {exc}") from exc
        except openai.APIError as exc:
            raise ChatCompletionsError(f"{self.base_url}: {exc.message}") from exc

    async def aclose(self) -> None:
        """Close the SDK client and its connections."""
        await self._client.close()


def _provider_message(body: object) -> str | None:
    """The provider's own error text from an SDK error body, if it has one.

    The SDK unwraps `{"error": {...}}` into `{"message": ...}`, and keeps a non-JSON body as text.
    """
    if isinstance(body, dict):
        error = body.get("error", body)
        message = error.get("message") if isinstance(error, dict) else None
        return message if isinstance(message, str) and message else None
    return body.strip() or None if isinstance(body, str) else None


# --- The model ----------------------------------------------------------------------------


class ChatCompletionsModel:
    """A model over chat-completions: each call streams one turn. `settings` are the rest of the
    request; `dialect` is where the provider departs from the standard, which each provider states
    (STANDARD when it departs nowhere); `origin` tags the reasoning it produces, and only reasoning
    from the same origin goes back with its opaque parts."""

    def __init__(
        self, transport: Transport, *, settings: Mapping[str, JsonValue], origin: str, dialect: ChatDialect
    ) -> None:
        model = settings.get("model")
        if not isinstance(model, str) or not model:
            raise ChatCompletionsError("settings need a model: the provider's model identifier")
        if taken := [name for name in OWN_FIELDS if name in settings]:
            raise ChatCompletionsError(f"settings can't set {', '.join(taken)}: the call gives them")
        self._transport = transport
        self._settings = dict(settings)
        self._origin = origin
        self._dialect = dialect

    async def __call__(
        self,
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[Tool] = (),
    ) -> AsyncGenerator[StreamEvent]:
        """Stream one turn: `system_message` first unless it is None (an empty string is sent as it
        is), then `messages` as given, even none. Yields text, reasoning and tool-call deltas as
        they arrive, then the turn's AssistantMessageEvent."""
        body = request(self._settings, system_message, messages, tools, dialect=self._dialect, origin=self._origin)
        async with aclosing(self._transport.stream(body)) as chunks:
            async with aclosing(events(chunks, dialect=self._dialect, origin=self._origin, base_url=self._transport.base_url)) as neutral:
                async for event in neutral:
                    yield event

    async def aclose(self) -> None:
        """Close the transport, and with it its SDK client."""
        await self._transport.aclose()


def chat_completions_model(
    base_url: Annotated[HttpUrl, Field(description="Base URL of the OpenAI-compatible API.")],
    api_key: Annotated[SecretStr, Field(description="API key; give it with !secret NAME.")],
    settings: Annotated[
        dict[str, JsonValue],
        Field(description="The rest of the request as JSON, sent as given: model (required), max_tokens, ..."),
    ],
    origin: Annotated[
        str | None,
        Field(min_length=1, description="Tags the reasoning it produces; defaults to <base_url>/chat-completions."),
    ] = None,
    timeout: Annotated[float, Field(gt=0, description="Request timeout in seconds.")] = 60,
    max_retries: Annotated[int, Field(ge=0, description="Retries on connection errors, 429 and 5xx.")] = 2,
) -> ChatCompletionsModel:
    """A chat-completions model that speaks the standard: how to reach the API, and the settings
    sent on every call."""
    url = str(base_url)
    transport = Transport(base_url=url, api_key=api_key, timeout=timeout, max_retries=max_retries)
    return ChatCompletionsModel(
        transport, settings=settings, origin=origin or f"{url.rstrip('/')}/chat-completions", dialect=STANDARD
    )


# --- The standard conversion: the request ---------------------------------------------------


def request(
    settings: Mapping[str, JsonValue],
    system_message: str | None,
    messages: Sequence[ConversationMessage],
    tools: Sequence[Tool],
    *,
    dialect: ChatDialect,
    origin: str,
) -> JsonObject:
    """The request: the settings, then the conversation and tools. No tools: none sent."""
    conversation: list[JsonValue] = []
    if system_message is not None:
        conversation.append({"role": "system", "content": system_message})
    for message in messages:
        match message:
            case UserMessage():
                conversation.append({"role": "user", "content": message.content})
            case ToolMessage():
                content = f"Error: {message.content}" if message.is_error else message.content
                conversation.append({"role": "tool", "tool_call_id": message.tool_call_id, "content": content})
            case AssistantMessage():
                conversation.append(_assistant(message, dialect, origin))
    body: JsonObject = {**settings, "messages": conversation, "stream": True}
    if tools:
        body["tools"] = [{"type": "function", "function": _function(tool)} for tool in tools]
    return body


def _assistant(message: AssistantMessage, dialect: ChatDialect, origin: str) -> JsonObject:
    blocks = message.blocks()
    text = "".join(block.text for block in blocks if isinstance(block, TextBlock))
    # Plain reasoning text has no tie to where it came from; reasoning that depends on another
    # origin's signature or encryption can't be sent here.
    reasoning = "".join(
        block.text
        for block in blocks
        if isinstance(block, ReasoningBlock) and (block.origin == origin or (block.signature is None and block.encrypted is None))
    )
    calls: list[JsonValue] = [
        {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": _arguments(call)}}
        for call in blocks
        if isinstance(call, ToolCallBlock)
    ]
    reply: JsonObject = {"role": "assistant"}
    if text:
        reply["content"] = text
    if reasoning:
        reply.update(dialect.write_reasoning(reasoning))
    if calls:
        reply["tool_calls"] = calls
    return reply


def _arguments(call: ToolCallBlock) -> str:
    """The arguments as JSON text: text exactly as the model produced it, a mapping as JSON."""
    return call.arguments if isinstance(call.arguments, str) else json.dumps(call.arguments)


def _function(tool: Tool) -> JsonObject:
    fields: JsonObject = {"name": tool.name}
    if tool.description is not None:
        fields["description"] = tool.description
    if tool.parameters is not None:
        fields["parameters"] = tool.parameters
    if tool.strict is not None:
        fields["strict"] = tool.strict
    return fields


# --- The standard conversion: the stream ------------------------------------------------------


async def events(
    chunks: AsyncIterator[JsonObject], *, dialect: ChatDialect, origin: str, base_url: str
) -> AsyncGenerator[StreamEvent]:
    """The chunks as neutral events: deltas as they come, then the turn's AssistantMessageEvent.
    Only the first choice is read. Usage is taken from whichever chunk carries it: some providers
    send it on the finishing chunk, others on a last chunk with no choices."""
    turn = Turn(origin)
    finish: str | None = None
    usage: Usage | None = None
    number = 0
    async for data in chunks:
        number += 1
        chunk = _read(Chunk, data, number, base_url)
        if chunk.usage is not None:
            usage = _usage(chunk.usage)
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        raw = data["choices"]
        delta = raw[0].get("delta") if isinstance(raw, list) and isinstance(raw[0], dict) else None
        pieces: list[StreamEvent | None] = [
            turn.reasoning(_REASONING, dialect.read_reasoning(delta) or "") if isinstance(delta, dict) else None,
            turn.text(_TEXT, choice.delta.content or ""),
        ]
        for fragment in choice.delta.tool_calls or []:
            function = fragment.function
            pieces.append(
                turn.call(
                    _CALLS + fragment.index,
                    id=fragment.id,
                    name=function.name if function is not None else None,
                    arguments=(function.arguments if function is not None else None) or "",
                )
            )
        for event in pieces:
            if event is not None:
                yield event
        if choice.finish_reason is not None:
            finish = choice.finish_reason
    try:
        yield turn.event(reason=FINISH.get(finish or "", "other"), provider_reason=finish, usage=usage)
    except ModelStreamError as exc:
        raise ChatCompletionsError(f"{base_url}: {exc}") from exc


def _read[T: BaseModel](model: type[T], data: JsonObject, number: int, base_url: str) -> T:
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        error = exc.errors()[0]
        where = ".".join(str(part) for part in error["loc"])
        raise ChatCompletionsError(f"{base_url}: chunk {number}: {where}: {error['msg']}") from exc


def _usage(usage: ChunkUsage) -> Usage:
    prompt, completion = usage.prompt_tokens_details, usage.completion_tokens_details
    return Usage(
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        cache_read_tokens=prompt.cached_tokens if prompt is not None else None,
        reasoning_tokens=completion.reasoning_tokens if completion is not None else None,
    )

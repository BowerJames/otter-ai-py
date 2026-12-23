"""Stream turns from the OpenAI Responses API as typed events. Async and CLI-free.

A streamer is a model on the Responses API, with the same call as every other model:

    streamer = openai_responses_streamer(base_url=..., api_key=..., model=..., ...)
    async with contextlib.aclosing(streamer(system_message=..., messages=..., tools=...)) as events:
        async for event in events:
            ...
    await streamer.aclose()

As a component:

    factory: otter_openai_responses:openai_responses_streamer
    config:
      base_url: https://api.openai.com/v1
      api_key: !secret OPENAI_API_KEY
      model: gpt-6-luna
      reasoning_effort: low

Each call is one `POST /responses` over HTTP, streamed as server-sent events. It is stateless:
the whole conversation is sent every time, with `store: false`, so nothing of it is kept by the
API, and with `include: [reasoning.encrypted_content]`, so the model's reasoning comes back
encrypted and can be sent again with the next turn: that is how reasoning carries on across tool
turns without the API keeping anything. The system message is sent as `instructions`.

`aclosing` guarantees the HTTP stream is closed as soon as the caller stops iterating.
"""

import json
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Annotated, Literal

import openai
from openai import AsyncOpenAI, Omit, omit
from openai.types.responses import (
    EasyInputMessageParam,
    FunctionToolParam,
    ResponseCompletedEvent,
    ResponseErrorEvent,
    ResponseFailedEvent,
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseFunctionToolCall,
    ResponseFunctionToolCallParam,
    ResponseIncludable,
    ResponseIncompleteEvent,
    ResponseInputItemParam,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseReasoningItem,
    ResponseReasoningItemParam,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseReasoningTextDeltaEvent,
    ResponseTextDeltaEvent,
    ResponseUsage,
)
from openai.types.responses.response_input_item_param import FunctionCallOutput as SDKFunctionCallOutput
from openai.types.shared_params import Reasoning as SDKReasoning
from pydantic import Field, HttpUrl, JsonValue, SecretStr

from otter_core.errors import OtterError
from otter_openai_responses.config import (
    FunctionCall,
    FunctionCallOutput,
    InputItem,
    Message as InputMessage,
    Reasoning,
    ReasoningEffort,
    ReasoningSummary,
    RequestSettings,
    Tool,
)
from otter_openai_responses.events import (
    Finish,
    Message,
    ReasoningDelta,
    ReplyFunctionCall,
    ReplyReasoning,
    ReplyText,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    Usage,
)

__all__ = ["OpenAIResponsesError", "OpenAIResponsesStreamer", "openai_responses_streamer"]

INCLUDE: list[ResponseIncludable] = ["reasoning.encrypted_content"]


class OpenAIResponsesError(OtterError):
    """The API rejected the request, failed mid-stream, or could not be reached."""


class OpenAIResponsesStreamer:
    """A model on the Responses API: each call streams one turn. Built by openai_responses_streamer;
    holds one SDK client, reused across calls until `aclose()`."""

    def __init__(self, client: AsyncOpenAI, base_url: str, settings: RequestSettings) -> None:
        self._client = client
        self._base_url = base_url
        self._settings = settings

    async def __call__(
        self,
        *,
        system_message: str | None,
        messages: Sequence[InputItem],
        tools: Sequence[Tool] = (),
    ) -> AsyncGenerator[StreamEvent]:
        """Stream one turn: `system_message` is sent as the instructions unless it is None (an
        empty string is sent as it is), and `messages` as the input items, in order, even none.

        Yields text, reasoning and function-call deltas as they arrive, then one ToolCall per
        complete call, then one Message holding the whole turn, then one Finish.

        Nothing is checked here beyond the items' shapes: what the API refuses arrives as an
        OpenAIResponsesError carrying its own message.
        """
        async with aclosing(
            _stream(self._client, self._base_url, self._settings, system_message, messages, tools)
        ) as events:
            async for event in events:
                yield event

    async def aclose(self) -> None:
        """Close the SDK client and its connections."""
        await self._client.close()


def openai_responses_streamer(
    base_url: Annotated[HttpUrl, Field(description="Base URL of the API, e.g. https://api.openai.com/v1.")],
    api_key: Annotated[SecretStr, Field(description="API key; give it with !secret NAME.")],
    model: Annotated[str, Field(min_length=1, description="The model's identifier.")],
    timeout: Annotated[float, Field(gt=0, description="Request timeout in seconds.")] = 60,
    max_retries: Annotated[int, Field(ge=0, description="Retries on connection errors, 429 and 5xx.")] = 2,
    reasoning_effort: Annotated[
        ReasoningEffort | None,
        Field(description="How much the model should think; models support different subsets."),
    ] = None,
    reasoning_summary: Annotated[
        ReasoningSummary | None,
        Field(description="Ask for a summary of the reasoning, streamed as reasoning deltas."),
    ] = None,
    max_output_tokens: Annotated[
        int | None, Field(ge=1, description="Cap on generated tokens, reasoning included.")
    ] = None,
    tool_choice: Annotated[
        Literal["none", "auto", "required"] | None,
        Field(description="Whether the model may (auto), must (required) or must not (none) call tools."),
    ] = None,
    parallel_tool_calls: Annotated[
        bool | None, Field(description="Whether the model may make several tool calls in one turn.")
    ] = None,
    temperature: Annotated[float | None, Field(ge=0, le=2, description="Sampling temperature.")] = None,
    top_p: Annotated[float | None, Field(ge=0, le=1, description="Nucleus sampling probability mass.")] = None,
    extra_body: Annotated[
        dict[str, JsonValue] | None, Field(description="Other fields, merged into the request body as-is.")
    ] = None,
) -> OpenAIResponsesStreamer:
    """A Responses API streamer: how to reach the API, and the settings sent on every call. Unset
    settings are left out of the request."""
    settings = RequestSettings(
        model=model,
        reasoning_effort=reasoning_effort,
        reasoning_summary=reasoning_summary,
        max_output_tokens=max_output_tokens,
        tool_choice=tool_choice,
        parallel_tool_calls=parallel_tool_calls,
        temperature=temperature,
        top_p=top_p,
        extra_body=extra_body or {},
    )
    client = AsyncOpenAI(
        base_url=str(base_url),
        api_key=api_key.get_secret_value(),
        timeout=timeout,
        max_retries=max_retries,
    )
    return OpenAIResponsesStreamer(client, str(base_url), settings)


@dataclass
class _Turn:
    """What a turn has produced so far."""

    calls: dict[int, int] = field(default_factory=dict)  # output index -> position among the calls
    items: dict[int, ReplyText | ReplyReasoning | ReplyFunctionCall] = field(default_factory=dict)
    status: str | None = None
    incomplete_reason: str | None = None
    usage: Usage | None = None


async def _stream(
    client: AsyncOpenAI,
    base_url: str,
    request: RequestSettings,
    system_message: str | None,
    messages: Sequence[InputItem],
    tools: Sequence[Tool],
) -> AsyncGenerator[StreamEvent]:
    """One turn over `client`; `base_url` names the API in error messages. No tools: none sent."""
    turn = _Turn()
    try:
        response = await client.responses.create(
            model=request.model,
            input=[_sdk_item(item) for item in messages],
            instructions=system_message if system_message is not None else omit,
            tools=[_sdk_tool(tool) for tool in tools] if tools else omit,
            tool_choice=_given(request.tool_choice),
            parallel_tool_calls=_given(request.parallel_tool_calls),
            reasoning=_reasoning(request),
            max_output_tokens=_given(request.max_output_tokens),
            temperature=_given(request.temperature),
            top_p=_given(request.top_p),
            store=False,
            include=INCLUDE,
            extra_body=request.extra_body or None,
            stream=True,
        )
        async with response:
            async for event in response:
                for mapped in _record(turn, event, base_url):
                    yield mapped
    except openai.APIStatusError as exc:
        detail = _provider_message(exc.body) or exc.message
        raise OpenAIResponsesError(f"{base_url}: HTTP {exc.status_code}: {detail}") from exc
    except openai.APIConnectionError as exc:
        raise OpenAIResponsesError(f"cannot reach {base_url}: {exc}") from exc
    except openai.APIError as exc:
        raise OpenAIResponsesError(f"{base_url}: {exc.message}") from exc
    output = [turn.items[index] for index in sorted(turn.items)]
    calls = [item for item in output if isinstance(item, ReplyFunctionCall)]
    for position, call in enumerate(calls):
        yield ToolCall(index=position, id=call.call_id, name=call.name, arguments=call.arguments)
    yield Message(output=output)
    yield Finish(status=turn.status, incomplete_reason=turn.incomplete_reason, usage=turn.usage)


def _record(turn: _Turn, event: object, base_url: str) -> list[StreamEvent]:
    """Note what `event` adds to the turn, and return what it streams."""
    match event:
        case ResponseTextDeltaEvent(delta=delta) if delta:
            return [TextDelta(text=delta)]
        case ResponseReasoningSummaryTextDeltaEvent(delta=delta) | ResponseReasoningTextDeltaEvent(delta=delta) if delta:
            return [ReasoningDelta(text=delta)]
        case ResponseOutputItemAddedEvent(item=ResponseFunctionToolCall() as call, output_index=index):
            position = turn.calls.setdefault(index, len(turn.calls))
            return [ToolCallDelta(index=position, id=call.call_id, name=call.name, arguments=call.arguments or "")]
        case ResponseFunctionCallArgumentsDeltaEvent(delta=delta, output_index=index) if delta:
            position = turn.calls.setdefault(index, len(turn.calls))
            return [ToolCallDelta(index=position, arguments=delta)]
        case ResponseOutputItemDoneEvent(item=item, output_index=index):
            reply = _reply_item(item)
            if reply is not None:
                turn.items[index] = reply
            return []
        case ResponseCompletedEvent(response=response) | ResponseIncompleteEvent(response=response):
            turn.status = response.status
            details = response.incomplete_details
            turn.incomplete_reason = details.reason if details is not None else None
            turn.usage = _usage(response.usage) if response.usage is not None else None
            return []
        case ResponseFailedEvent(response=response):
            error = response.error
            detail = f"{error.code}: {error.message}" if error is not None else "the response failed"
            raise OpenAIResponsesError(f"{base_url}: {detail}")
        case ResponseErrorEvent(code=code, message=message):
            raise OpenAIResponsesError(f"{base_url}: {code + ': ' if code else ''}{message}")
    return []


def _reply_item(item: object) -> ReplyText | ReplyReasoning | ReplyFunctionCall | None:
    match item:
        case ResponseOutputMessage(content=content):
            text = "".join(part.text for part in content if part.type == "output_text")
            return ReplyText(text=text) if text else None
        case ResponseReasoningItem():
            return ReplyReasoning(
                id=item.id,
                summary=[part.text for part in item.summary],
                text=[part.text for part in item.content or []],
                encrypted_content=item.encrypted_content,
            )
        case ResponseFunctionToolCall():
            return ReplyFunctionCall(call_id=item.call_id, name=item.name, arguments=item.arguments)
    return None  # the API's own tools' items: not handled here


def _usage(usage: ResponseUsage) -> Usage:
    """The API's counts. The SDK doesn't check a response's fields, so a count the API left out
    (cache writes are newer than the rest) is None rather than an error."""
    details = usage.input_tokens_details
    return Usage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        cached_tokens=getattr(details, "cached_tokens", None),
        cache_write_tokens=getattr(details, "cache_write_tokens", None),
        reasoning_tokens=getattr(usage.output_tokens_details, "reasoning_tokens", None),
    )


def _reasoning(request: RequestSettings) -> SDKReasoning | Omit:
    if request.reasoning_effort is None and request.reasoning_summary is None:
        return omit
    reasoning = SDKReasoning()
    if request.reasoning_effort is not None:
        reasoning["effort"] = request.reasoning_effort
    if request.reasoning_summary is not None:
        reasoning["summary"] = request.reasoning_summary
    return reasoning


def _provider_message(body: object) -> str | None:
    """The API's own error text from an SDK error body, if it has one.

    The SDK unwraps `{"error": {...}}` into `{"message": ...}`, and keeps a non-JSON body as text.
    """
    if isinstance(body, dict):
        error = body.get("error", body)
        message = error.get("message") if isinstance(error, dict) else None
        return message if isinstance(message, str) and message else None
    return body.strip() or None if isinstance(body, str) else None


def _given[T](value: T | None) -> T | Omit:
    """Unset settings are left out of the request, rather than sent as null."""
    return omit if value is None else value


def _sdk_item(item: InputMessage | Reasoning | FunctionCall | FunctionCallOutput) -> ResponseInputItemParam:
    match item:
        case InputMessage():
            return EasyInputMessageParam(type="message", role=item.role, content=item.content)
        case Reasoning():
            reasoning = ResponseReasoningItemParam(
                type="reasoning", id=item.id, summary=[{"type": "summary_text", "text": text} for text in item.summary]
            )
            if item.encrypted_content is not None:
                reasoning["encrypted_content"] = item.encrypted_content
            return reasoning
        case FunctionCall():
            arguments = item.arguments
            return ResponseFunctionToolCallParam(
                type="function_call",
                call_id=item.call_id,
                name=item.name,
                arguments=arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False),
            )
        case FunctionCallOutput():
            return SDKFunctionCallOutput(type="function_call_output", call_id=item.call_id, output=item.output)


def _sdk_tool(tool: Tool) -> FunctionToolParam:
    """Unset `strict` is sent as false: the API's own default (true) needs a schema written for it,
    and every other protocol leaves it off."""
    function = FunctionToolParam(
        type="function",
        name=tool.name,
        parameters=dict(tool.parameters) if tool.parameters is not None else {"type": "object", "properties": {}},
        strict=tool.strict if tool.strict is not None else False,
    )
    if tool.description is not None:
        function["description"] = tool.description
    return function

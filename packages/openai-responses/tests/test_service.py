import json
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI
from pydantic import HttpUrl, SecretStr, TypeAdapter

from otter_openai_responses.config import InputItem, RequestSettings, Tool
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
from otter_openai_responses.service import (
    OpenAIResponsesError,
    OpenAIResponsesStreamer,
    openai_responses_streamer,
)

BASE_URL = "https://llm.test/v1"
ITEMS = TypeAdapter(list[InputItem])
HI = ITEMS.validate_python([{"role": "user", "content": "hi"}])
PLAIN = {"model": "test-model", "input": [{"type": "message", "role": "user", "content": "hi"}], "stream": True,
         "store": False, "include": ["reasoning.encrypted_content"]}

Handler = Callable[[httpx2.Request], httpx2.Response]

USAGE = {"input_tokens": 20, "input_tokens_details": {"cached_tokens": 8, "cache_write_tokens": 12},
         "output_tokens": 10, "output_tokens_details": {"reasoning_tokens": 4}, "total_tokens": 30}


def text_item(text: str, item_id: str = "msg_1") -> dict[str, Any]:
    return {"type": "message", "id": item_id, "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


def reasoning_item(summary: list[str], encrypted: str | None = "enc-1", item_id: str = "rs_1") -> dict[str, Any]:
    item: dict[str, Any] = {"type": "reasoning", "id": item_id, "summary": [{"type": "summary_text", "text": t} for t in summary]}
    if encrypted is not None:
        item["encrypted_content"] = encrypted
    return item


def call_item(call_id: str, arguments: str, name: str = "locker_code", item_id: str = "fc_1") -> dict[str, Any]:
    return {"type": "function_call", "id": item_id, "call_id": call_id, "name": name, "arguments": arguments}


def turn(*items: dict[str, Any], status: str = "completed", reason: str | None = None, usage: Any = USAGE) -> bytes:
    """A turn's server-sent events as the API streams them: each item added, its deltas, done, then the end."""
    events: list[dict[str, Any]] = []
    base = {"id": "resp_1", "object": "response", "created_at": 0, "model": "test-model", "output": [],
            "status": "in_progress", "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}
    events.append({"type": "response.created", "response": base})
    for index, item in enumerate(items):
        added = {**item}
        if item["type"] == "message":
            added["content"] = []
        elif item["type"] == "function_call":
            added["arguments"] = ""
        elif item["type"] == "reasoning":
            added["summary"] = []
        events.append({"type": "response.output_item.added", "output_index": index, "item": added})
        if item["type"] == "message":
            for part in item["content"]:
                events.append({"type": "response.output_text.delta", "item_id": item["id"], "output_index": index,
                               "content_index": 0, "delta": part["text"], "logprobs": []})
        elif item["type"] == "function_call":
            for piece in (item["arguments"][:5], item["arguments"][5:]):
                events.append({"type": "response.function_call_arguments.delta", "item_id": item["id"],
                               "output_index": index, "delta": piece})
        elif item["type"] == "reasoning":
            for summary_index, part in enumerate(item["summary"]):
                events.append({"type": "response.reasoning_summary_text.delta", "item_id": item["id"],
                               "output_index": index, "summary_index": summary_index, "delta": part["text"]})
        events.append({"type": "response.output_item.done", "output_index": index, "item": item})
    final = {**base, "status": status, "output": list(items), "usage": usage,
             "incomplete_details": {"reason": reason} if reason is not None else None}
    events.append({"type": f"response.{status}", "response": final})
    return sse(*events)


def sse(*events: dict[str, Any]) -> bytes:
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps({**event, 'sequence_number': number})}\n\n"
        for number, event in enumerate(events)
    ).encode()


def sse_response(body: bytes | AsyncIterator[bytes]) -> httpx2.Response:
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def mock_client(handler: Handler, **hooks: Any) -> AsyncOpenAI:
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler), **hooks)
    return AsyncOpenAI(base_url=BASE_URL, api_key="test-key", max_retries=0, http_client=http)


def streamer(handler: Handler, **settings: Any) -> OpenAIResponsesStreamer:
    return OpenAIResponsesStreamer(mock_client(handler), BASE_URL, RequestSettings(model="test-model", **settings))


async def collect(
    handler: Handler, *, system: str | None = None, items: Any = None, tools: Any = None, **settings: Any
) -> list[StreamEvent]:
    model = streamer(handler, **settings)
    given = ITEMS.validate_python(items) if items is not None else HI
    return [
        event
        async for event in model(
            system_message=system, messages=given, tools=[Tool.model_validate(tool) for tool in tools or []]
        )
    ]


def recording(body: bytes) -> tuple[list[httpx2.Request], Handler]:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return sse_response(body)

    return requests, handler


# --- Streaming -------------------------------------------------------------------------------


async def test_a_plain_turn() -> None:
    events = await collect(lambda _: sse_response(turn(text_item("Hello"))))
    assert events == [
        TextDelta(text="Hello"),
        Message(output=[ReplyText(text="Hello")]),
        Finish(
            status="completed",
            usage=Usage(
                input_tokens=20,
                output_tokens=10,
                total_tokens=30,
                cached_tokens=8,
                cache_write_tokens=12,
                reasoning_tokens=4,
            ),
        ),
    ]


async def test_a_turn_that_reasons_and_calls_a_tool() -> None:
    body = turn(reasoning_item(["Need ", "Ada's code."]), call_item("call_1", '{"name":"Ada"}'))
    events = await collect(lambda _: sse_response(body))
    assert events == [
        ReasoningDelta(text="Need "),
        ReasoningDelta(text="Ada's code."),
        ToolCallDelta(index=0, id="call_1", name="locker_code"),
        ToolCallDelta(index=0, arguments='{"nam'),
        ToolCallDelta(index=0, arguments='e":"Ada"}'),
        ToolCall(index=0, id="call_1", name="locker_code", arguments='{"name":"Ada"}'),
        Message(
            output=[
                ReplyReasoning(id="rs_1", summary=["Need ", "Ada's code."], encrypted_content="enc-1"),
                ReplyFunctionCall(call_id="call_1", name="locker_code", arguments='{"name":"Ada"}'),
            ]
        ),
        Finish(status="completed", usage=events[-1].usage if isinstance(events[-1], Finish) else None),
    ]


async def test_calls_are_numbered_in_the_order_made_whatever_else_comes_between() -> None:
    body = turn(
        call_item("call_a", "{}", item_id="fc_a"),
        reasoning_item([], encrypted=None, item_id="rs_2"),
        call_item("call_b", '{"x":1}', name="other", item_id="fc_b"),
    )
    events = await collect(lambda _: sse_response(body))
    calls = [event for event in events if isinstance(event, ToolCall)]
    assert calls == [
        ToolCall(index=0, id="call_a", name="locker_code", arguments="{}"),
        ToolCall(index=1, id="call_b", name="other", arguments='{"x":1}'),
    ]
    assert {event.index for event in events if isinstance(event, ToolCallDelta) and event.id == "call_b"} == {1}
    message = next(event for event in events if isinstance(event, Message))
    assert [item.type for item in message.output] == ["function_call", "reasoning", "function_call"]


async def test_an_incomplete_turn_says_why() -> None:
    events = await collect(lambda _: sse_response(turn(text_item("47"), status="incomplete", reason="max_output_tokens")))
    assert events[-2:] == [
        Message(output=[ReplyText(text="47")]),
        Finish(status="incomplete", incomplete_reason="max_output_tokens", usage=events[-1].usage),  # type: ignore[union-attr]
    ]


async def test_items_of_the_apis_own_tools_are_left_out() -> None:
    search = {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search", "query": "x"}}
    events = await collect(lambda _: sse_response(turn(search, text_item("Found it."))))
    assert Message(output=[ReplyText(text="Found it.")]) in events


async def test_cache_counts_the_api_leaves_out_are_none() -> None:
    usage = {"input_tokens": 20, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 10,
             "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 30}
    events = await collect(lambda _: sse_response(turn(text_item("Hi"), usage=usage)))
    assert events[-1] == Finish(
        status="completed",
        usage=Usage(input_tokens=20, output_tokens=10, total_tokens=30, cached_tokens=0, reasoning_tokens=0),
    )


async def test_a_turn_without_usage_still_finishes() -> None:
    events = await collect(lambda _: sse_response(turn(text_item("Hi"), usage=None)))
    assert events[-1] == Finish(status="completed", usage=None)


# --- The request -----------------------------------------------------------------------------


async def test_unset_fields_are_left_out_of_the_request() -> None:
    requests, handler = recording(turn(text_item("Hi")))
    await collect(handler)
    assert json.loads(requests[0].content) == PLAIN
    assert requests[0].url == f"{BASE_URL}/responses"
    assert requests[0].headers["authorization"] == "Bearer test-key"


@pytest.mark.parametrize(("system", "sent"), [("Answer briefly.", "Answer briefly."), ("", "")])
async def test_the_system_message_is_sent_as_the_instructions(system: str, sent: str) -> None:
    requests, handler = recording(turn(text_item("Hi")))
    await collect(handler, system=system)
    assert json.loads(requests[0].content) == {**PLAIN, "instructions": sent}


async def test_set_fields_and_extra_body_are_sent() -> None:
    requests, handler = recording(turn(text_item("Hi")))
    await collect(
        handler,
        reasoning_effort="high",
        reasoning_summary="auto",
        max_output_tokens=2000,
        tool_choice="required",
        parallel_tool_calls=False,
        temperature=0.5,
        top_p=0.9,
        extra_body={"service_tier": "flex"},
    )
    assert json.loads(requests[0].content) == {
        **PLAIN,
        "reasoning": {"effort": "high", "summary": "auto"},
        "max_output_tokens": 2000,
        "tool_choice": "required",
        "parallel_tool_calls": False,
        "temperature": 0.5,
        "top_p": 0.9,
        "service_tier": "flex",
    }


@pytest.mark.parametrize(
    ("settings", "reasoning"),
    [({"reasoning_effort": "none"}, {"effort": "none"}), ({"reasoning_summary": "concise"}, {"summary": "concise"})],
)
async def test_reasoning_sends_only_what_is_set(settings: dict[str, Any], reasoning: dict[str, Any]) -> None:
    requests, handler = recording(turn(text_item("Hi")))
    await collect(handler, **settings)
    assert json.loads(requests[0].content)["reasoning"] == reasoning


async def test_tools_are_sent_flat_with_strict_off_unless_asked() -> None:
    requests, handler = recording(turn(text_item("Hi")))
    tools = [
        {"name": "locker_code", "description": "Look up a locker.",
         "parameters": {"type": "object", "properties": {"name": {"type": "string"}}}},
        {"name": "ping"},
        {"name": "exact", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}, "strict": True},
    ]
    await collect(handler, tools=tools)
    assert json.loads(requests[0].content)["tools"] == [
        {"type": "function", "name": "locker_code", "description": "Look up a locker.",
         "parameters": {"type": "object", "properties": {"name": {"type": "string"}}}, "strict": False},
        {"type": "function", "name": "ping", "parameters": {"type": "object", "properties": {}}, "strict": False},
        {"type": "function", "name": "exact", "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
         "strict": True},
    ]


async def test_every_input_item_is_sent_as_given() -> None:
    requests, handler = recording(turn(text_item("Thanks.")))
    items = [
        {"type": "message", "role": "user", "content": "What is Ada's locker code?"},
        {"type": "reasoning", "id": "rs_1", "summary": ["Need Ada's code."], "encrypted_content": "enc-1"},
        {"type": "reasoning", "id": "rs_2"},
        {"type": "function_call", "call_id": "call_1", "name": "locker_code", "arguments": '{"name": "Ada"}'},
        {"type": "function_call", "call_id": "call_2", "name": "locker_code", "arguments": {"name": "Zoë"}},
        {"type": "function_call_output", "call_id": "call_1", "output": "4711"},
        {"type": "function_call_output", "call_id": "call_2", "output": "Error: no locker"},
        {"type": "message", "role": "assistant", "content": "4711"},
    ]
    await collect(handler, items=items)
    assert json.loads(requests[0].content)["input"] == [
        {"type": "message", "role": "user", "content": "What is Ada's locker code?"},
        {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Need Ada's code."}],
         "encrypted_content": "enc-1"},
        {"type": "reasoning", "id": "rs_2", "summary": []},
        {"type": "function_call", "call_id": "call_1", "name": "locker_code", "arguments": '{"name": "Ada"}'},
        {"type": "function_call", "call_id": "call_2", "name": "locker_code", "arguments": '{"name": "Zoë"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "4711"},
        {"type": "function_call_output", "call_id": "call_2", "output": "Error: no locker"},
        {"type": "message", "role": "assistant", "content": "4711"},
    ]


async def test_an_empty_conversation_is_sent_as_given() -> None:
    requests, handler = recording(turn(text_item("Hi")))
    await collect(handler, items=[])
    assert json.loads(requests[0].content)["input"] == []


async def test_a_turns_output_continues_the_conversation() -> None:
    body = turn(reasoning_item(["Need Ada's code."]), call_item("call_1", '{"name":"Ada"}'))
    events = await collect(lambda _: sse_response(body))
    message = next(event for event in events if isinstance(event, Message))
    following: list[Any] = []
    for item in message.output:
        match item:
            case ReplyReasoning():
                following.append({"type": "reasoning", "id": item.id, "summary": item.summary,
                                  "encrypted_content": item.encrypted_content})
            case ReplyFunctionCall():
                following.append({"type": "function_call", "call_id": item.call_id, "name": item.name,
                                  "arguments": item.arguments})
    requests, handler = recording(turn(text_item("4711")))
    await collect(handler, items=[*following, {"type": "function_call_output", "call_id": "call_1", "output": "4711"}])
    assert [item["type"] for item in json.loads(requests[0].content)["input"]] == [
        "reasoning", "function_call", "function_call_output"]


# --- Errors ----------------------------------------------------------------------------------


async def test_http_error_carries_the_apis_message() -> None:
    message = "On this model, function tools conflict with the requested 'reasoning_effort'."
    with pytest.raises(OpenAIResponsesError) as raised:
        await collect(lambda _: httpx2.Response(400, json={"error": {"message": message, "type": "invalid_request_error"}}))
    assert str(raised.value) == f"{BASE_URL}: HTTP 400: {message}"


async def test_http_error_with_a_plain_text_body() -> None:
    with pytest.raises(OpenAIResponsesError, match=f"^{BASE_URL}: HTTP 502: bad gateway$"):
        await collect(lambda _: httpx2.Response(502, text="bad gateway\n"))


async def test_connection_error() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    with pytest.raises(OpenAIResponsesError, match=f"^cannot reach {BASE_URL}: "):
        await collect(refuse)


async def test_a_failed_response_is_an_error() -> None:
    failed = {"type": "response.failed", "response": {
        "id": "resp_1", "object": "response", "created_at": 0, "model": "test-model", "output": [], "status": "failed",
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "error": {"code": "server_error", "message": "The model failed."}}}
    with pytest.raises(OpenAIResponsesError, match=f"^{BASE_URL}: server_error: The model failed.$"):
        await collect(lambda _: sse_response(sse(failed)))


async def test_an_error_event_is_an_error() -> None:
    error = {"type": "error", "code": "rate_limit_exceeded", "message": "Slow down.", "param": None}
    with pytest.raises(OpenAIResponsesError, match=f"^{BASE_URL}: rate_limit_exceeded: Slow down.$"):
        await collect(lambda _: sse_response(sse(error)))


# --- The streamer ----------------------------------------------------------------------------


async def test_stopping_early_closes_the_http_response() -> None:
    responses: list[httpx2.Response] = []

    async def record(response: httpx2.Response) -> None:
        responses.append(response)

    async def body() -> AsyncIterator[bytes]:
        yield sse({"type": "response.output_text.delta", "item_id": "m", "output_index": 0, "content_index": 0,
                   "delta": "first", "logprobs": []})
        yield sse({"type": "response.output_text.delta", "item_id": "m", "output_index": 0, "content_index": 0,
                   "delta": "second", "logprobs": []})

    client = mock_client(lambda _: sse_response(body()), event_hooks={"response": [record]})
    model = OpenAIResponsesStreamer(client, BASE_URL, RequestSettings(model="test-model"))
    async with aclosing(model(system_message=None, messages=HI)) as events:
        async for event in events:
            assert event == TextDelta(text="first")
            assert not responses[0].is_closed
            break
    assert responses[0].is_closed


async def test_the_streamer_reuses_one_client_and_aclose_closes_it() -> None:
    requests, handler = recording(turn(text_item("Hi")))
    model = streamer(handler)
    for _ in range(2):
        [event async for event in model(system_message=None, messages=HI)]
    assert len(requests) == 2
    await model.aclose()
    assert model._client.is_closed()


async def test_factory_builds_the_client_and_settings() -> None:
    model = openai_responses_streamer(
        base_url=HttpUrl(BASE_URL),
        api_key=SecretStr("factory-key"),
        model="gpt-6-luna",
        timeout=5,
        max_retries=0,
        reasoning_effort="low",
    )
    try:
        assert model._client.api_key == "factory-key"
        assert str(model._client.base_url).rstrip("/") == BASE_URL
        assert (model._client.timeout, model._client.max_retries) == (5, 0)
        assert model._settings.model == "gpt-6-luna"
        assert model._settings.reasoning_effort == "low"
        assert model._settings.reasoning_summary is None
        assert model._settings.extra_body == {}
    finally:
        await model.aclose()

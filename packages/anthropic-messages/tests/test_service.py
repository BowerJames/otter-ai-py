import json
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from typing import Any

import httpx2
import pytest
from pydantic import HttpUrl, SecretStr, TypeAdapter

from otter_anthropic_messages.config import JsonObject
from otter_anthropic_messages.service import (
    AnthropicMessagesError,
    AnthropicMessagesModel,
    Transport,
    anthropic_messages_model,
)
from otter_model_stream.conversation import AssistantMessage, Message, ReasoningBlock, TextBlock
from otter_model_stream.events import AssistantMessageEvent, ReasoningDelta, StreamEvent, TextDelta, ToolCallDelta, Usage
from otter_model_stream.service import ConversationMessage
from otter_tools.config import Tool
from otter_tools.conversation import ToolCallBlock

BASE_URL = "https://llm.test"
ORIGIN = "test/anthropic-messages"
MESSAGES = TypeAdapter(list[Message])
HI: list[ConversationMessage] = list(MESSAGES.validate_python([{"role": "user", "content": "hi"}]))
WEATHER = Tool.model_validate({
    "name": "get_weather",
    "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
})
CALL = {"type": "tool_call", "id": "c1", "name": "get_weather", "arguments": {"city": "Paris"}}

Handler = Callable[[httpx2.Request], httpx2.Response]


def sse_response(body: bytes | AsyncIterator[bytes]) -> httpx2.Response:
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def sse(*events: dict[str, Any]) -> bytes:
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


def message_start(**usage: Any) -> dict[str, Any]:
    return {"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "test-model", "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0, **usage}}}


def message_end(stop: str = "end_turn", **usage: Any) -> list[dict[str, Any]]:
    return [
        {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
         "usage": {"output_tokens": 1, **usage}},
        {"type": "message_stop"},
    ]


def text_block(index: int, text: str) -> list[dict[str, Any]]:
    return [
        {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": index},
    ]


def thinking_block(index: int, text: str, signature: str) -> list[dict[str, Any]]:
    return [
        {"type": "content_block_start", "index": index, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": index, "delta": {"type": "thinking_delta", "thinking": text[:5]}},
        {"type": "content_block_delta", "index": index, "delta": {"type": "thinking_delta", "thinking": text[5:]}},
        {"type": "content_block_delta", "index": index, "delta": {"type": "signature_delta", "signature": signature}},
        {"type": "content_block_stop", "index": index},
    ]


def tool_block(index: int, id: str, name: str, *pieces: str) -> list[dict[str, Any]]:
    return [
        {"type": "content_block_start", "index": index, "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}},
        *({"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": piece}} for piece in pieces),
        {"type": "content_block_stop", "index": index},
    ]


THOUGHT = sse(message_start(input_tokens=12), *thinking_block(0, "Think it through.", "sig-1"), *text_block(1, "Done."), *message_end())
"""A turn that thinks, signed, then answers."""


def said(text: str) -> bytes:
    return sse(message_start(), *text_block(0, text), *message_end())


def transport(handler: Handler, **http: Any) -> Transport:
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler), **http)
    return Transport(base_url=BASE_URL, api_key=SecretStr("test-key"), max_retries=0, http_client=client)


def model(handler: Handler, **settings: Any) -> AnthropicMessagesModel:
    return AnthropicMessagesModel(
        transport(handler), settings={"model": "test-model", "max_tokens": 1000, **settings}, origin=ORIGIN
    )


def recording(bodies: list[dict[str, Any]], body: bytes) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return sse_response(body)

    return handler


async def collect(
    messages_model: AnthropicMessagesModel, messages: Any = None, tools: Any = (), system_message: str | None = None
) -> list[StreamEvent]:
    conversation = messages if messages is not None else HI
    async with aclosing(messages_model(system_message=system_message, messages=conversation, tools=tools)) as events:
        return [event async for event in events]


def conversation(*messages: dict[str, Any]) -> list[ConversationMessage]:
    return list(MESSAGES.validate_python(list(messages)))


def last(events: list[StreamEvent]) -> AssistantMessageEvent:
    event = events[-1]
    assert isinstance(event, AssistantMessageEvent)
    return event


# --- The transport ---------------------------------------------------------------------------


async def test_the_transport_sends_the_body_exactly_and_yields_each_event_as_sent() -> None:
    bodies: list[dict[str, Any]] = []
    sent = [message_start(), {"type": "vendor_ping", "x": [1, None]}, *text_block(0, "Hi"), *message_end()]
    body: JsonObject = {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}], "stream": True,
                        "cache_control": {"type": "ephemeral", "ttl": "1h"}, "thinking": {"type": "enabled", "budget_tokens": 1024}}
    link = transport(recording(bodies, sse(*sent)))
    async with aclosing(link.stream(body)) as stream:
        received = [data async for data in stream]
    assert bodies == [body]
    assert received == sent


async def test_an_http_error_carries_the_providers_message_and_never_the_key() -> None:
    body = {"type": "error", "error": {"type": "invalid_request_error", "message": "unknown model: test-model"}}
    with pytest.raises(AnthropicMessagesError, match=r"^https://llm\.test: HTTP 400: unknown model: test-model$") as raised:
        await collect(model(lambda _: httpx2.Response(400, json=body)))
    assert "test-key" not in str(raised.value)


async def test_a_connection_error_names_the_endpoint() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no route", request=request)

    with pytest.raises(AnthropicMessagesError, match=r"^cannot reach https://llm\.test"):
        await collect(model(refuse))


async def test_an_error_event_mid_stream_is_an_error() -> None:
    body = sse(message_start(), {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
    with pytest.raises(AnthropicMessagesError, match="Overloaded"):
        await collect(model(lambda _: sse_response(body)))


async def test_stopping_early_closes_the_http_response() -> None:
    responses: list[httpx2.Response] = []

    async def remember(response: httpx2.Response) -> None:
        responses.append(response)

    async def body() -> AsyncIterator[bytes]:
        yield THOUGHT.split(b"event: content_block_stop")[0]
        raise AssertionError("the stream was read past the point the caller stopped")

    messages_model = AnthropicMessagesModel(
        transport(lambda _: sse_response(body()), event_hooks={"response": [remember]}),
        settings={"model": "m", "max_tokens": 10},
        origin=ORIGIN,
    )
    async with aclosing(messages_model(system_message=None, messages=HI)) as events:
        async for event in events:
            assert isinstance(event, ReasoningDelta)
            break
    assert responses and responses[0].is_closed


async def test_the_model_reuses_one_client_and_aclose_closes_it() -> None:
    bodies: list[dict[str, Any]] = []
    messages_model = model(recording(bodies, said("ok")))
    for _ in range(2):
        await collect(messages_model)
    await messages_model.aclose()
    assert len(bodies) == 2
    assert messages_model._transport._client.is_closed()


# --- The stream ------------------------------------------------------------------------------


async def test_tool_use_becomes_calls_with_parsed_input() -> None:
    body = sse(message_start(), *tool_block(0, "c1", "get_weather", '{"city": ', '"Paris"}'),
               *tool_block(1, "c2", "get_weather", '{"city": "Tokyo"}'), *message_end("tool_use"))
    events = await collect(model(lambda _: sse_response(body)), tools=[WEATHER])
    assert [(delta.index, delta.arguments) for delta in events if isinstance(delta, ToolCallDelta)] == [
        (0, ""), (0, '{"city": '), (0, '"Paris"}'), (1, ""), (1, '{"city": "Tokyo"}')
    ]
    event = last(events)
    assert event.message is not None
    assert [(call.id, call.arguments) for call in event.message.tool_calls()] == [("c1", {"city": "Paris"}), ("c2", {"city": "Tokyo"})]
    assert (event.reason, event.provider_reason) == ("tool_calls", "tool_use")


async def test_thinking_keeps_its_signature_and_origin() -> None:
    events = await collect(model(lambda _: sse_response(THOUGHT)))
    assert [event.text for event in events if isinstance(event, ReasoningDelta)] == ["Think", " it through."]
    assert [event.text for event in events if isinstance(event, TextDelta)] == ["Done."]
    message = last(events).message
    assert message is not None
    assert message.blocks() == [
        ReasoningBlock(type="reasoning", text="Think it through.", origin=ORIGIN, signature="sig-1"),
        TextBlock(type="text", text="Done."),
    ]


async def test_usage_counts_the_whole_prompt_with_its_cache_read() -> None:
    body = sse(message_start(input_tokens=53, cache_read_input_tokens=4416, cache_creation_input_tokens=0),
               *text_block(0, "ok"), *message_end(output_tokens=3))
    usage = last(await collect(model(lambda _: sse_response(body)))).usage
    assert usage is not None
    assert usage.cache_read_tokens == 4416
    assert usage.input_tokens == 53 + 4416


async def test_usage_takes_message_starts_input_and_message_deltas_updates() -> None:
    body = sse(message_start(input_tokens=5, cache_creation_input_tokens=900), *text_block(0, "ok"),
               *message_end(output_tokens=7, cache_read_input_tokens=0))
    assert last(await collect(model(lambda _: sse_response(body)))).usage == Usage(
        input_tokens=905, output_tokens=7, cache_read_tokens=0, cache_write_tokens=900
    )


async def test_redacted_thinking_keeps_its_data() -> None:
    body = sse(
        message_start(),
        {"type": "content_block_start", "index": 0, "content_block": {"type": "redacted_thinking", "data": "blob"}},
        {"type": "content_block_stop", "index": 0},
        *text_block(1, "Hi."),
        *message_end(),
    )
    message = last(await collect(model(lambda _: sse_response(body)))).message
    assert message is not None
    assert message.blocks()[0] == ReasoningBlock(type="reasoning", text="", origin=ORIGIN, encrypted="blob")


async def test_empty_text_is_left_out_and_any_tool_name_is_kept() -> None:
    body = sse(
        message_start(),
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1,
         "content_block": {"type": "tool_use", "id": "c1", "name": "files.read", "input": {}}},
        {"type": "content_block_stop", "index": 1},
        *message_end("tool_use"),
    )
    message = last(await collect(model(lambda _: sse_response(body)))).message
    assert message == AssistantMessage(
        role="assistant", content=[ToolCallBlock(type="tool_call", id="c1", name="files.read", arguments={})]
    )


async def test_a_turn_with_no_content_has_no_message() -> None:
    body = sse(message_start(), *message_end())
    event = last(await collect(model(lambda _: sse_response(body))))
    assert (event.message, event.reason, event.provider_reason) == (None, "stop", "end_turn")


async def test_unknown_events_and_deltas_are_skipped() -> None:
    body = sse(
        message_start(),
        {"type": "vendor_ping"},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "citations_delta", "citation": {}}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi."}},
        {"type": "content_block_stop", "index": 0},
        *message_end(),
    )
    message = last(await collect(model(lambda _: sse_response(body)))).message
    assert message == AssistantMessage(role="assistant", content=[TextBlock(type="text", text="Hi.")])


async def test_an_unknown_block_is_refused() -> None:
    body = sse(
        message_start(),
        {"type": "content_block_start", "index": 0,
         "content_block": {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {}}},
        *message_end(),
    )
    with pytest.raises(AnthropicMessagesError, match=r"event 2: the reply has a server_tool_use block, which this package doesn't support"):
        await collect(model(lambda _: sse_response(body)))


async def test_an_event_that_breaks_the_standard_fails_at_the_field() -> None:
    body = sse(
        message_start(),
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": 5}},
    )
    with pytest.raises(AnthropicMessagesError, match=r"^https://llm\.test: event 3: delta\.text: "):
        await collect(model(lambda _: sse_response(body)))


async def test_tool_input_that_isnt_a_json_object_is_an_error() -> None:
    body = sse(
        message_start(),
        {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "c1", "name": "f", "input": {}}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "[1]"}},
        *message_end("tool_use"),
    )
    with pytest.raises(AnthropicMessagesError, match="the tool call in block 0 has input that is not a JSON object"):
        await collect(model(lambda _: sse_response(body)))


# --- The request -----------------------------------------------------------------------------


async def test_the_request_is_the_settings_then_the_conversation() -> None:
    bodies: list[dict[str, Any]] = []
    messages_model = model(recording(bodies, said("ok")), cache_control={"type": "ephemeral", "ttl": "1h"})
    await collect(messages_model, system_message="Be brief.", tools=[WEATHER, Tool(name="no_args")])
    assert bodies[0] == {
        "model": "test-model",
        "max_tokens": 1000,
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
        "system": "Be brief.",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "tools": [
            {"name": "get_weather", "description": WEATHER.description, "input_schema": WEATHER.parameters},
            {"name": "no_args", "input_schema": {"type": "object", "properties": {}}},
        ],
    }


async def test_no_system_message_and_no_tools_send_none_but_empty_values_are_sent() -> None:
    bodies: list[dict[str, Any]] = []
    messages_model = model(recording(bodies, said("ok")))
    await collect(messages_model)
    await collect(messages_model, messages=[], system_message="")
    assert "system" not in bodies[0] and "tools" not in bodies[0]
    assert (bodies[1]["system"], bodies[1]["messages"]) == ("", [])


async def test_consecutive_tool_results_go_back_in_one_user_message() -> None:
    bodies: list[dict[str, Any]] = []
    history = conversation(
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [CALL, {**CALL, "id": "c2", "arguments": '{"city": "Tokyo"}'}]},
        {"role": "tool", "tool_call_id": "c1", "content": "14 C"},
        {"role": "tool", "tool_call_id": "c2", "content": "late", "is_error": True},
        {"role": "user", "content": "thanks"},
    )
    await collect(model(recording(bodies, said("ok"))), messages=history)
    assert bodies[0]["messages"] == [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "c1", "name": "get_weather", "input": {"city": "Paris"}},
            {"type": "tool_use", "id": "c2", "name": "get_weather", "input": {"city": "Tokyo"}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "c1", "content": "14 C"},
            {"type": "tool_result", "tool_use_id": "c2", "content": "late", "is_error": True},
        ]},
        {"role": "user", "content": "thanks"},
    ]


async def test_only_this_origins_signed_or_redacted_thinking_goes_back() -> None:
    bodies: list[dict[str, Any]] = []
    history = conversation(
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [
            {"type": "reasoning", "text": "plain"},
            {"type": "reasoning", "text": "unsigned, ours", "origin": ORIGIN},
            {"type": "reasoning", "text": "theirs", "origin": "other/anthropic-messages", "signature": "sig-0"},
            {"type": "reasoning", "text": "ours", "origin": ORIGIN, "signature": "sig-1"},
            {"type": "reasoning", "origin": ORIGIN, "encrypted": "blob"},
            {"type": "text", "text": "Answer."},
        ]},
        {"role": "user", "content": "again"},
    )
    await collect(model(recording(bodies, said("ok"))), messages=history)
    assert bodies[0]["messages"][1]["content"] == [
        {"type": "thinking", "thinking": "ours", "signature": "sig-1"},
        {"type": "redacted_thinking", "data": "blob"},
        {"type": "text", "text": "Answer."},
    ]


async def test_an_assistant_message_left_empty_is_left_out() -> None:
    bodies: list[dict[str, Any]] = []
    history = conversation(
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [{"type": "reasoning", "text": "r", "origin": "elsewhere/chat-completions"}]},
        {"role": "user", "content": "again"},
    )
    await collect(model(recording(bodies, said("ok"))), messages=history)
    assert [m["role"] for m in bodies[0]["messages"]] == ["user", "user"]


@pytest.mark.parametrize(("arguments", "message"), [("{oops", "not valid JSON"), ("[1]", "must be a JSON object")])
async def test_argument_text_must_be_a_json_object(arguments: str, message: str) -> None:
    history = conversation({"role": "user", "content": "q"}, {"role": "assistant", "content": [{**CALL, "arguments": arguments}]})
    with pytest.raises(AnthropicMessagesError, match=f"^https://llm\\.test: tool call 'c1': arguments .*{message}"):
        await collect(model(lambda _: sse_response(said("ok"))), messages=history)


async def test_a_turns_message_continues_the_conversation() -> None:
    first = await collect(model(lambda _: sse_response(THOUGHT)))
    reply = last(first).message
    assert reply is not None
    bodies: list[dict[str, Any]] = []
    await collect(model(recording(bodies, said("ok"))), messages=[*HI, reply, *conversation({"role": "user", "content": "more"})])
    [reasoning, text] = reply.blocks()
    assert isinstance(reasoning, ReasoningBlock) and isinstance(text, TextBlock)
    assert bodies[0]["messages"][1] == {"role": "assistant", "content": [
        {"type": "thinking", "thinking": reasoning.text, "signature": reasoning.signature},
        {"type": "text", "text": text.text},
    ]}


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"model": "m"}, "settings need max_tokens"),
        ({"max_tokens": 10}, "settings need model"),
        ({"model": "m", "max_tokens": 10, "system": "x", "tools": []}, "settings can't set system, tools: the call gives them"),
    ],
)
def test_settings_need_the_required_fields_and_cant_set_the_calls(settings: dict[str, Any], message: str) -> None:
    with pytest.raises(AnthropicMessagesError, match=message):
        AnthropicMessagesModel(transport(lambda _: sse_response(b"")), settings=settings, origin=ORIGIN)


async def test_the_factory_builds_the_transport_and_a_standard_model() -> None:
    messages_model = anthropic_messages_model(
        base_url=HttpUrl(BASE_URL), api_key=SecretStr("factory-key"), settings={"model": "some-model", "max_tokens": 4096},
        timeout=5, max_retries=0,
    )
    try:
        client = messages_model._transport._client
        assert client.api_key == "factory-key"
        assert str(client.base_url).rstrip("/") == BASE_URL
        assert (client.timeout, client.max_retries) == (5, 0)
        assert messages_model._settings == {"model": "some-model", "max_tokens": 4096}
        assert messages_model._origin == f"{BASE_URL}/anthropic-messages"
    finally:
        await messages_model.aclose()

import json
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from typing import Any

import httpx2
import pytest
from pydantic import HttpUrl, SecretStr, TypeAdapter

from otter_chat_completions.config import STANDARD, ChatDialect, JsonObject
from otter_chat_completions.service import ChatCompletionsError, ChatCompletionsModel, Transport, chat_completions_model
from otter_model_stream.config import Tool
from otter_model_stream.conversation import (
    AssistantMessage,
    Message,
    ReasoningBlock,
    TextBlock,
)
from otter_model_stream.events import AssistantMessageEvent, ReasoningDelta, StreamEvent, TextDelta, ToolCallDelta, Usage
from otter_model_stream.service import ConversationMessage

BASE_URL = "https://llm.test/v1"
ORIGIN = "test/chat-completions"
MESSAGES = TypeAdapter(list[Message])
HI: list[ConversationMessage] = list(MESSAGES.validate_python([{"role": "user", "content": "hi"}]))
WEATHER = Tool.model_validate({
    "name": "get_weather",
    "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
})


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


THOUGHTS = ChatDialect(
    read_reasoning=lambda delta: _text(delta.get("x_thoughts")),
    write_reasoning=lambda text: {"x_thoughts": text},
)
"""A made-up provider's dialect: reasoning in a field of its own, x_thoughts, both ways."""

Handler = Callable[[httpx2.Request], httpx2.Response]


def sse_response(body: bytes | AsyncIterator[bytes]) -> httpx2.Response:
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def sse(*chunks: dict[str, Any]) -> bytes:
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks).encode() + b"data: [DONE]\n\n"


def chunk(
    *,
    content: str | None = None,
    reasoning: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish: str | None = None,
    usage: dict[str, Any] | None = None,
    choices: bool = True,
) -> dict[str, Any]:
    delta: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning is not None:
        delta["x_thoughts"] = reasoning
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    body: dict[str, Any] = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if choices else [],
    }
    if usage is not None:
        body["usage"] = usage
    return body


def transport(handler: Handler, **http: Any) -> Transport:
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler), **http)
    return Transport(base_url=BASE_URL, api_key=SecretStr("test-key"), max_retries=0, http_client=client)


def model(handler: Handler, dialect: ChatDialect = STANDARD, **settings: Any) -> ChatCompletionsModel:
    return ChatCompletionsModel(transport(handler), settings={"model": "test-model", **settings}, origin=ORIGIN, dialect=dialect)


def recording(bodies: list[dict[str, Any]], body: bytes) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return sse_response(body)

    return handler


async def collect(chat: ChatCompletionsModel, messages: Any = None, tools: Any = (), system_message: str | None = None) -> list[StreamEvent]:
    conversation = messages if messages is not None else HI
    async with aclosing(chat(system_message=system_message, messages=conversation, tools=tools)) as events:
        return [event async for event in events]


def conversation(*messages: dict[str, Any]) -> list[ConversationMessage]:
    return list(MESSAGES.validate_python(list(messages)))


def last(events: list[StreamEvent]) -> AssistantMessageEvent:
    event = events[-1]
    assert isinstance(event, AssistantMessageEvent)
    return event


# --- The transport ---------------------------------------------------------------------------


async def test_the_transport_sends_the_body_exactly_and_yields_each_chunk_as_sent() -> None:
    bodies: list[dict[str, Any]] = []
    sent = [{**chunk(content="Hi", reasoning="think"), "x_vendor": {"a": [1, None]}}, chunk(finish="stop")]
    body: JsonObject = {"model": "m", "messages": [{"role": "user", "content": "hi", "vendor_x": 1}], "stream": True,
            "vendor_flag": {"a": [1, 2]}, "temperature": 0.5}
    link = transport(recording(bodies, sse(*sent)))
    async with aclosing(link.stream(body)) as chunks:
        received = [data async for data in chunks]
    assert bodies == [body]
    assert received == sent


async def test_the_transport_retries_a_server_error() -> None:
    calls: list[int] = []

    def flaky(request: httpx2.Request) -> httpx2.Response:
        calls.append(1)
        return httpx2.Response(500, json={"error": {"message": "boom"}}) if len(calls) == 1 else sse_response(sse(chunk(finish="stop")))

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(flaky))
    link = Transport(base_url=BASE_URL, api_key=SecretStr("k"), max_retries=1, http_client=client)
    async with aclosing(link.stream({"model": "m", "messages": []})) as chunks:
        assert len([data async for data in chunks]) == 1
    assert len(calls) == 2


async def test_an_http_error_carries_the_providers_message_and_never_the_key() -> None:
    with pytest.raises(ChatCompletionsError) as raised:
        await collect(model(lambda _: httpx2.Response(401, json={"error": {"message": "invalid api key"}})))
    assert str(raised.value) == f"{BASE_URL}: HTTP 401: invalid api key"
    assert "test-key" not in str(raised.value)


async def test_an_http_error_with_a_plain_text_body() -> None:
    with pytest.raises(ChatCompletionsError, match=r"HTTP 502: bad gateway$"):
        await collect(model(lambda _: httpx2.Response(502, text="bad gateway")))


async def test_a_connection_error_names_the_endpoint() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused")

    with pytest.raises(ChatCompletionsError, match=r"cannot reach https://llm\.test/v1"):
        await collect(model(refuse))


async def test_an_error_sent_mid_stream_is_an_error() -> None:
    body = f"data: {json.dumps(chunk(content='Hel'))}\n\ndata: {json.dumps({'error': {'message': 'overloaded'}})}\n\n"
    with pytest.raises(ChatCompletionsError, match="overloaded"):
        await collect(model(lambda _: sse_response(body.encode())))


async def test_stopping_early_closes_the_http_response() -> None:
    responses: list[httpx2.Response] = []

    async def record(response: httpx2.Response) -> None:
        responses.append(response)

    async def body() -> AsyncIterator[bytes]:
        yield f"data: {json.dumps(chunk(content='first'))}\n\n".encode()
        yield f"data: {json.dumps(chunk(content='second'))}\n\n".encode()

    chat = ChatCompletionsModel(
        transport(lambda _: sse_response(body()), event_hooks={"response": [record]}), settings={"model": "m"}, origin=ORIGIN,
        dialect=STANDARD,
    )
    async with aclosing(chat(system_message=None, messages=HI)) as events:
        async for event in events:
            assert event == TextDelta(text="first")
            assert not responses[0].is_closed
            break
    assert responses[0].is_closed


async def test_the_model_reuses_one_client_and_aclose_closes_it() -> None:
    bodies: list[dict[str, Any]] = []
    chat = model(recording(bodies, sse(chunk(finish="stop"))))
    for _ in range(2):
        await collect(chat)
    await chat.aclose()
    assert len(bodies) == 2
    assert chat._transport._client.is_closed()


# --- The stream ------------------------------------------------------------------------------


def call(index: int, arguments: str, id: str | None = None, name: str | None = None) -> dict[str, Any]:
    """A tool-call fragment as a delta carries it."""
    fragment: dict[str, Any] = {"index": index, "function": {"arguments": arguments}}
    if id is not None:
        fragment |= {"id": id, "type": "function"}
        fragment["function"]["name"] = name
    return fragment


TURN = sse(
    chunk(reasoning="Think"),
    chunk(reasoning="ing."),
    chunk(content="Checking."),
    chunk(tool_calls=[call(0, '{"city": ', id="call_1", name="get_weather")]),
    chunk(tool_calls=[call(0, '"Paris"}')]),
    chunk(tool_calls=[call(1, '{"city": "Tokyo"}', id="call_2", name="get_weather")]),
    chunk(finish="tool_calls"),
    chunk(choices=False, usage={"prompt_tokens": 20, "completion_tokens": 9, "total_tokens": 29}),
)
"""A turn that thinks (in the made-up dialect's field), says something and calls two tools."""


async def test_the_standard_reads_no_reasoning_from_the_stream() -> None:
    events = await collect(model(lambda _: sse_response(TURN)), tools=[WEATHER])
    assert not [event for event in events if isinstance(event, ReasoningDelta)]
    message = last(events).message
    assert message is not None and [block.type for block in message.blocks()] == ["text", "tool_call", "tool_call"]


async def test_a_dialect_reads_reasoning_from_the_stream_before_text_and_calls() -> None:
    events = await collect(model(lambda _: sse_response(TURN), dialect=THOUGHTS), tools=[WEATHER])
    assert [event.text for event in events if isinstance(event, ReasoningDelta)] == ["Think", "ing."]
    event = last(events)
    assert event.message is not None
    blocks = event.message.blocks()
    assert [block.type for block in blocks] == ["reasoning", "text", "tool_call", "tool_call"]
    assert blocks[0] == ReasoningBlock(type="reasoning", text="Thinking.", origin=ORIGIN)
    assert (event.reason, event.provider_reason) == ("tool_calls", "tool_calls")


WHOLE = sse(
    chunk(tool_calls=[call(0, '{"city": "Paris"}', id="call_1", name="get_weather")]),
    chunk(tool_calls=[call(1, '{"city": "Tokyo"}', id="call_2", name="get_weather")]),
    chunk(finish="tool_calls"),
)
FRAGMENTED = sse(
    chunk(tool_calls=[call(0, "", id="call_1", name="get_weather")]),
    chunk(tool_calls=[call(0, '{"ci'), call(1, "", id="call_2", name="get_weather")]),
    chunk(tool_calls=[call(1, '{"city": "Tok'), call(0, 'ty": "Paris"}')]),
    chunk(tool_calls=[call(1, 'yo"}')]),
    chunk(finish="tool_calls"),
)


@pytest.mark.parametrize("body", [WHOLE, FRAGMENTED], ids=["whole", "fragmented"])
async def test_tool_calls_are_assembled_from_their_fragments(body: bytes) -> None:
    events = await collect(model(lambda _: sse_response(body)), tools=[WEATHER])
    deltas = [event for event in events if isinstance(event, ToolCallDelta)]
    event = last(events)
    assert event.message is not None
    calls = event.message.tool_calls()
    assert [(made.name, json.loads(str(made.arguments))) for made in calls] == [
        ("get_weather", {"city": "Paris"}),
        ("get_weather", {"city": "Tokyo"}),
    ]
    for number, made in enumerate(calls):
        fragments = [delta for delta in deltas if delta.index == number]
        assert (fragments[0].id, fragments[0].name) == (made.id, made.name)
        assert "".join(fragment.arguments for fragment in fragments) == made.arguments
    assert {event.type for event in events} == {"tool_call_delta", "assistant_message"}
    assert (event.reason, event.provider_reason) == ("tool_calls", "tool_calls")


async def test_usage_on_a_last_chunk_with_no_choices() -> None:
    usage = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    body = sse(chunk(content="Hi"), chunk(finish="stop"), chunk(choices=False, usage=usage))
    assert last(await collect(model(lambda _: sse_response(body)))).usage == Usage(input_tokens=5, output_tokens=2)


@pytest.mark.parametrize(("details", "cached"), [({"cached_tokens": 1920}, 1920), ({"cached_tokens": 0}, 0), (None, None)])
async def test_cache_reads_reach_the_neutral_usage(details: dict[str, int] | None, cached: int | None) -> None:
    usage: dict[str, Any] = {"prompt_tokens": 2040, "completion_tokens": 11, "total_tokens": 2051}
    if details is not None:
        usage["prompt_tokens_details"] = details
    body = sse(chunk(content="Rule 4."), chunk(finish="stop", usage=usage))
    found = last(await collect(model(lambda _: sse_response(body)))).usage
    assert found is not None
    assert (found.input_tokens, found.cache_read_tokens, found.cache_write_tokens) == (2040, cached, None)


async def test_a_stream_without_a_finish_reason_still_finishes() -> None:
    event = last(await collect(model(lambda _: sse_response(sse(chunk(content="Hi"))))))
    assert (event.reason, event.provider_reason, event.usage) == ("other", None, None)


async def test_a_tool_call_without_an_id_is_an_error() -> None:
    fragment = {"index": 0, "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
    body = sse(chunk(tool_calls=[fragment]), chunk(finish="tool_calls"))
    with pytest.raises(ChatCompletionsError, match=r"^https://llm\.test/v1: tool call 0 arrived without an id$"):
        await collect(model(lambda _: sse_response(body)))


async def test_a_chunk_of_only_a_providers_own_fields_is_skipped() -> None:
    body = sse({"x_vendor_ping": True}, chunk(content="Hi."), chunk(finish="stop"))
    message = last(await collect(model(lambda _: sse_response(body)))).message
    assert message == AssistantMessage(role="assistant", content=[TextBlock(type="text", text="Hi.")])


async def test_a_chunk_that_breaks_the_standard_fails_at_the_field() -> None:
    bad = chunk()
    bad["choices"][0]["delta"]["content"] = 5
    body = sse(chunk(content="Hi"), bad)
    with pytest.raises(ChatCompletionsError, match=r"^https://llm\.test/v1: chunk 2: choices\.0\.delta\.content: "):
        await collect(model(lambda _: sse_response(body)))


# --- The request -----------------------------------------------------------------------------


async def test_the_request_is_the_settings_then_the_conversation() -> None:
    bodies: list[dict[str, Any]] = []
    chat = model(recording(bodies, sse(chunk(finish="stop"))), max_tokens=10, stream_options={"include_usage": True}, tool_stream=True)
    await collect(chat, system_message="Be brief.")
    assert bodies[0] == {
        "model": "test-model",
        "max_tokens": 10,
        "stream_options": {"include_usage": True},
        "tool_stream": True,
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}],
        "stream": True,
    }


async def test_no_system_message_and_no_tools_send_none() -> None:
    bodies: list[dict[str, Any]] = []
    await collect(model(recording(bodies, sse(chunk(finish="stop")))))
    assert bodies[0]["messages"] == [{"role": "user", "content": "hi"}]
    assert "tools" not in bodies[0]


async def test_an_empty_conversation_and_an_empty_system_message_are_sent_as_given() -> None:
    bodies: list[dict[str, Any]] = []
    chat = model(recording(bodies, sse(chunk(finish="stop"))))
    await collect(chat, messages=[])
    await collect(chat, messages=[], system_message="")
    assert bodies[0]["messages"] == []
    assert bodies[1]["messages"] == [{"role": "system", "content": ""}]


async def test_tools_and_a_tool_conversation_are_sent() -> None:
    bodies: list[dict[str, Any]] = []
    history = conversation(
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": [{"type": "tool_call", "id": "call_1", "name": "get_weather", "arguments": {"city": "Paris"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "14°C, light rain"},
        {"role": "tool", "tool_call_id": "call_1", "content": "late", "is_error": True},
    )
    await collect(model(recording(bodies, sse(chunk(finish="stop")))), messages=history, tools=[WEATHER, Tool(name="no_args", strict=True)])
    assert bodies[0]["messages"] == [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "14°C, light rain"},
        {"role": "tool", "tool_call_id": "call_1", "content": "Error: late"},
    ]
    assert bodies[0]["tools"] == [
        {"type": "function", "function": WEATHER.model_dump(exclude_none=True)},
        {"type": "function", "function": {"name": "no_args", "strict": True}},
    ]


async def test_raw_argument_text_is_sent_unchanged() -> None:
    bodies: list[dict[str, Any]] = []
    raw = '{ "city":"Paris" '  # even malformed JSON goes back as the model produced it
    history = conversation(
        {"role": "assistant", "content": [{"type": "tool_call", "id": "c1", "name": "get_weather", "arguments": raw}]},
        {"role": "tool", "tool_call_id": "c1", "content": "rain"},
    )
    await collect(model(recording(bodies, sse(chunk(finish="stop")))), messages=history)
    assert bodies[0]["messages"][0]["tool_calls"][0]["function"]["arguments"] == raw


REASONED = (
    {"role": "user", "content": "q"},
    {"role": "assistant", "content": [
        {"type": "reasoning", "text": "plain. ", "origin": "elsewhere/chat-completions"},
        {"type": "reasoning", "text": "signed. ", "origin": "other/anthropic-messages", "signature": "sig"},
        {"type": "reasoning", "text": "ours.", "origin": ORIGIN},
        {"type": "text", "text": "Checking."},
    ]},
    {"role": "user", "content": "again"},
)


async def test_the_standard_sends_reasoning_back_nowhere() -> None:
    bodies: list[dict[str, Any]] = []
    await collect(model(recording(bodies, sse(chunk(finish="stop")))), messages=conversation(*REASONED))
    assert bodies[0]["messages"][1] == {"role": "assistant", "content": "Checking."}


async def test_a_dialect_gets_plain_reasoning_and_its_own_but_not_anothers_signed_reasoning() -> None:
    bodies: list[dict[str, Any]] = []
    await collect(model(recording(bodies, sse(chunk(finish="stop"))), dialect=THOUGHTS), messages=conversation(*REASONED))
    assert bodies[0]["messages"][1] == {"role": "assistant", "content": "Checking.", "x_thoughts": "plain. ours."}


async def test_a_turns_message_continues_the_conversation() -> None:
    events = await collect(model(lambda _: sse_response(TURN), dialect=THOUGHTS), tools=[WEATHER])
    reply = last(events).message
    assert reply is not None
    results = [{"role": "tool", "tool_call_id": made.id, "content": "10°C"} for made in reply.tool_calls()]
    bodies: list[dict[str, Any]] = []
    history = [*HI, reply, *conversation(*results)]
    await collect(model(recording(bodies, sse(chunk(finish="stop"))), dialect=THOUGHTS), messages=history, tools=[WEATHER])
    assert bodies[0]["messages"][1:] == [
        {"role": "assistant", "content": "Checking.", "x_thoughts": "Thinking.", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
            {"id": "call_2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "10°C"},
        {"role": "tool", "tool_call_id": "call_2", "content": "10°C"},
    ]

@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({}, "settings need a model"),
        ({"model": ""}, "settings need a model"),
        ({"model": "m", "messages": [], "stream": False}, "settings can't set messages, stream: the call gives them"),
    ],
)
def test_settings_need_a_model_and_cant_set_the_calls_fields(settings: dict[str, Any], message: str) -> None:
    with pytest.raises(ChatCompletionsError, match=message):
        ChatCompletionsModel(transport(lambda _: sse_response(b"")), settings=settings, origin=ORIGIN, dialect=STANDARD)


async def test_the_factory_builds_the_transport_and_a_standard_model() -> None:
    chat = chat_completions_model(
        base_url=HttpUrl(BASE_URL), api_key=SecretStr("factory-key"), settings={"model": "some-model"}, timeout=5, max_retries=0
    )
    try:
        client = chat._transport._client
        assert client.api_key == "factory-key"
        assert str(client.base_url).rstrip("/") == BASE_URL
        assert (client.timeout, client.max_retries) == (5, 0)
        assert chat._settings == {"model": "some-model"}
        assert chat._origin == f"{BASE_URL}/chat-completions"
        assert chat._dialect == ChatDialect()
    finally:
        await chat.aclose()

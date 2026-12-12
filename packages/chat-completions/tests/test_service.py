import json
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from pathlib import Path
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI
from pydantic import HttpUrl, SecretStr

from otter_chat_completions.config import ClientConfig, RequestConfig, StreamConfig, StreamOptions
from otter_chat_completions.config import AssistantMessage
from otter_chat_completions.events import (
    Finish,
    Message,
    ReasoningDelta,
    ReplyFunction,
    ReplyMessage,
    ReplyToolCall,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    Usage,
)
from otter_chat_completions.config import RequestSettings, Tool, UserMessage
from otter_chat_completions.service import (
    ChatCompletionsError,
    ChatCompletionsStreamer,
    chat_completions_streamer,
    make_client,
    stream,
)

FIXTURES = Path(__file__).parent / "fixtures"
BASE_URL = "https://llm.test/v1"

Handler = Callable[[httpx2.Request], httpx2.Response]


def make_config(**request: Any) -> StreamConfig:
    return StreamConfig(
        client=ClientConfig(base_url=HttpUrl(BASE_URL), api_key=SecretStr("config-key")),
        request=RequestConfig.model_validate(
            {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], **request}
        ),
    )


def mock_client(handler: Handler) -> AsyncOpenAI:
    transport = httpx2.MockTransport(handler)
    return AsyncOpenAI(
        base_url=BASE_URL, api_key="test-key", max_retries=0, http_client=httpx2.AsyncClient(transport=transport)
    )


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
        delta["reasoning_content"] = reasoning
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


async def collect(config: StreamConfig, handler: Handler) -> list[StreamEvent]:
    return [event async for event in stream(config, client=mock_client(handler))]


async def test_replays_a_recorded_zai_stream_with_reasoning() -> None:
    fixture = FIXTURES / "zai_reasoning.sse"
    recorded = [
        json.loads(line.removeprefix("data: "))
        for line in fixture.read_text(encoding="utf-8").splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    deltas = [c["choices"][0]["delta"] for c in recorded]

    events = await collect(make_config(), lambda _: sse_response(fixture.read_bytes()))

    reasoning = "".join(e.text for e in events if isinstance(e, ReasoningDelta))
    text = "".join(e.text for e in events if isinstance(e, TextDelta))
    assert reasoning and reasoning == "".join(d.get("reasoning_content") or "" for d in deltas)
    assert text and text == "".join(d.get("content") or "" for d in deltas)
    last_reasoning = max(i for i, e in enumerate(events) if isinstance(e, ReasoningDelta))
    first_text = min(i for i, e in enumerate(events) if isinstance(e, TextDelta))
    assert last_reasoning < first_text
    assert events[-1] == Finish(
        reason="stop", usage=Usage(prompt_tokens=27, completion_tokens=91, total_tokens=118, reasoning_tokens=19)
    )
    assert sum(isinstance(e, Finish) for e in events) == 1


async def test_openai_style_usage_chunk_after_finish() -> None:
    usage = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    body = sse(
        chunk(content=""),
        chunk(content="Hel"),
        chunk(content="lo"),
        chunk(finish="stop"),
        chunk(choices=False, usage=usage),
    )

    events = await collect(make_config(), lambda _: sse_response(body))

    assert events == [
        TextDelta(text="Hel"),
        TextDelta(text="lo"),
        Message(message=ReplyMessage(content="Hello")),
        Finish(reason="stop", usage=Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7)),
    ]


async def test_stream_without_finish_reason_still_finishes() -> None:
    events = await collect(make_config(), lambda _: sse_response(sse(chunk(content="partial"))))
    assert events == [
        TextDelta(text="partial"),
        Message(message=ReplyMessage(content="partial")),
        Finish(reason=None, usage=None),
    ]


async def test_unset_fields_are_left_out_of_the_request() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return sse_response(sse(chunk(finish="stop")))

    await collect(make_config(), handler)

    body = json.loads(requests[0].content)
    assert body == {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    assert requests[0].url == f"{BASE_URL}/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer test-key"


async def test_set_fields_and_extra_body_are_sent() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return sse_response(sse(chunk(finish="stop")))

    config = make_config(
        temperature=0.5,
        top_p=0.9,
        max_tokens=10,
        max_completion_tokens=20,
        stop=["END"],
        seed=7,
        stream_options=StreamOptions(include_usage=True),
        extra_body={"thinking": {"type": "disabled"}},
    )
    await collect(config, handler)

    body = json.loads(requests[0].content)
    assert body["temperature"] == 0.5
    assert body["top_p"] == 0.9
    assert body["max_tokens"] == 10
    assert body["max_completion_tokens"] == 20
    assert body["stop"] == ["END"]
    assert body["seed"] == 7
    assert body["stream_options"] == {"include_usage": True}
    assert body["thinking"] == {"type": "disabled"}


async def test_every_role_is_sent_as_given() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return sse_response(sse(chunk(finish="stop")))

    roles = ["system", "developer", "user", "assistant"]
    await collect(make_config(messages=[{"role": role, "content": f"as {role}"} for role in roles]), handler)

    assert json.loads(requests[0].content)["messages"] == [{"role": r, "content": f"as {r}"} for r in roles]


async def test_http_error_becomes_chat_completions_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, json={"error": {"message": "invalid api key"}})

    with pytest.raises(ChatCompletionsError) as exc_info:
        await collect(make_config(), handler)
    assert str(exc_info.value) == "https://llm.test/v1: HTTP 401: invalid api key"
    assert "test-key" not in str(exc_info.value)


async def test_http_error_with_a_plain_text_body() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(502, text="bad gateway")

    with pytest.raises(ChatCompletionsError, match=r"HTTP 502: bad gateway$"):
        await collect(make_config(), handler)


async def test_connection_error_becomes_chat_completions_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection refused")

    with pytest.raises(ChatCompletionsError, match=r"cannot reach https://llm\.test/v1"):
        await collect(make_config(), handler)


async def test_error_event_mid_stream_becomes_chat_completions_error() -> None:
    body = f"data: {json.dumps(chunk(content='Hel'))}\n\ndata: {json.dumps({'error': {'message': 'overloaded'}})}\n\n"

    with pytest.raises(ChatCompletionsError, match="overloaded"):
        await collect(make_config(), lambda _: sse_response(body.encode()))


async def test_stopping_early_closes_the_http_response() -> None:
    responses: list[httpx2.Response] = []

    async def record(response: httpx2.Response) -> None:
        responses.append(response)

    async def body() -> AsyncIterator[bytes]:
        yield f"data: {json.dumps(chunk(content='first'))}\n\n".encode()
        yield f"data: {json.dumps(chunk(content='second'))}\n\n".encode()

    http = httpx2.AsyncClient(
        transport=httpx2.MockTransport(lambda _: sse_response(body())), event_hooks={"response": [record]}
    )
    client = AsyncOpenAI(base_url=BASE_URL, api_key="test-key", max_retries=0, http_client=http)

    async with aclosing(stream(make_config(), client=client)) as events:
        async for event in events:
            assert event == TextDelta(text="first")
            assert not responses[0].is_closed
            break

    assert responses[0].is_closed


def test_make_client_uses_the_config() -> None:
    client = make_client(make_config().client)
    assert client.api_key == "config-key"
    assert str(client.base_url).rstrip("/") == BASE_URL
    assert client.max_retries == 2
    assert client.timeout == 60


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


@pytest.mark.parametrize("fixture", ["zai_tool_calls_buffered.sse", "zai_tool_calls_streamed.sse"])
async def test_replays_recorded_zai_tool_calls(fixture: str) -> None:
    body = (FIXTURES / fixture).read_bytes()
    events = await collect(make_config(tools=[WEATHER_TOOL]), lambda _: sse_response(body))

    deltas = [event for event in events if isinstance(event, ToolCallDelta)]
    calls = [event for event in events if isinstance(event, ToolCall)]
    assert [(call.index, call.name, json.loads(call.arguments)) for call in calls] == [
        (0, "get_weather", {"city": "Paris"}),
        (1, "get_weather", {"city": "Tokyo"}),
    ]
    assert all(call.id.startswith("call_") for call in calls)
    for call in calls:
        fragments = [delta for delta in deltas if delta.index == call.index]
        assert fragments[0].id == call.id
        assert fragments[0].name == call.name
        assert "".join(fragment.arguments for fragment in fragments) == call.arguments
    # Fragments stream first, then the complete calls, then the whole turn, then Finish.
    assert events[: len(deltas)] == deltas
    assert events[len(deltas) : -2] == calls
    assert events[-2] == Message(
        message=ReplyMessage(
            tool_calls=[
                ReplyToolCall(id=call.id, function=ReplyFunction(name=call.name, arguments=call.arguments))
                for call in calls
            ]
        )
    )
    assert isinstance(events[-1], Finish)
    assert events[-1].reason == "tool_calls"


async def test_streamed_tool_calls_arrive_in_fragments() -> None:
    body = (FIXTURES / "zai_tool_calls_streamed.sse").read_bytes()
    events = await collect(make_config(tools=[WEATHER_TOOL]), lambda _: sse_response(body))
    deltas = [event for event in events if isinstance(event, ToolCallDelta)]
    assert len(deltas) > 2
    assert all(delta.id is None and delta.name is None for delta in deltas if delta.arguments in ("city", "}"))


async def test_tools_and_tool_conversation_are_sent() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return sse_response(sse(chunk(content="Rainy.", finish="stop")))

    config = make_config(
        messages=[
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "call_1", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "14°C, light rain"},
        ],
        tools=[WEATHER_TOOL, {"function": {"name": "no_args"}}],
        tool_choice="auto",
        parallel_tool_calls=True,
    )
    await collect(config, handler)

    body = json.loads(requests[0].content)
    assert body["messages"] == [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "14°C, light rain"},
    ]
    assert body["tools"] == [WEATHER_TOOL, {"type": "function", "function": {"name": "no_args"}}]
    assert body["tool_choice"] == "auto"
    assert body["parallel_tool_calls"] is True


async def test_tool_fields_are_left_out_when_unset() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return sse_response(sse(chunk(finish="stop")))

    await collect(make_config(), handler)
    assert not {"tools", "tool_choice", "parallel_tool_calls"} & set(json.loads(requests[0].content))


async def test_tool_call_without_an_id_is_an_error() -> None:
    fragment = {"index": 0, "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
    body = sse(chunk(tool_calls=[fragment]), chunk(finish="tool_calls"))
    with pytest.raises(ChatCompletionsError, match="tool call 0 arrived without an id"):
        await collect(make_config(), lambda _: sse_response(body))


async def test_message_event_holds_the_whole_turn() -> None:
    """Reasoning, then text, then tool calls in one recorded Z.ai turn."""
    fixture = FIXTURES / "zai_reasoning_text_tool_calls.sse"
    events = await collect(make_config(tools=[WEATHER_TOOL]), lambda _: sse_response(fixture.read_bytes()))

    [message] = [event for event in events if isinstance(event, Message)]
    reply = message.message
    assert reply.reasoning_content == "".join(e.text for e in events if isinstance(e, ReasoningDelta))
    assert reply.content == "".join(e.text for e in events if isinstance(e, TextDelta))
    calls = [event for event in events if isinstance(event, ToolCall)]
    assert reply.reasoning_content and reply.content and len(calls) == 3
    assert [(c.id, c.function.name, c.function.arguments) for c in reply.tool_calls or []] == [
        (call.id, call.name, call.arguments) for call in calls
    ]
    assert events[-2] is message
    assert isinstance(events[-1], Finish)
    assert events[-1].reason == "tool_calls"


async def test_message_event_continues_the_conversation_unchanged() -> None:
    """The message event is valid config input, and it is sent back exactly as received."""
    fixture = FIXTURES / "zai_reasoning_text_tool_calls.sse"
    events = await collect(make_config(tools=[WEATHER_TOOL]), lambda _: sse_response(fixture.read_bytes()))
    [message] = [event for event in events if isinstance(event, Message)]
    reply = message.message.model_dump(mode="json")
    assert isinstance(AssistantMessage.model_validate(reply), AssistantMessage)

    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return sse_response(sse(chunk(content="Rome is warmest.", finish="stop")))

    results = [
        {"role": "tool", "tool_call_id": call["id"], "content": "10°C"} for call in reply["tool_calls"]
    ]
    await collect(
        make_config(messages=[{"role": "user", "content": "q"}, reply, *results], tools=[WEATHER_TOOL]), handler
    )
    sent = json.loads(requests[0].content)["messages"][1]
    assert sent == {key: value for key, value in reply.items() if value is not None}


async def test_reasoning_effort_and_reasoning_content_are_sent() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return sse_response(sse(chunk(content="ok", finish="stop")))

    config = make_config(
        messages=[
            {"role": "user", "content": "q"},
            {"role": "assistant", "reasoning_content": "Think first.", "content": "Earlier answer."},
            {"role": "user", "content": "And now?"},
        ],
        reasoning_effort="low",
    )
    await collect(config, handler)

    body = json.loads(requests[0].content)
    assert body["reasoning_effort"] == "low"
    assert body["messages"][1] == {
        "role": "assistant",
        "content": "Earlier answer.",
        "reasoning_content": "Think first.",
    }


async def test_reasoning_fields_are_left_out_when_unset() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return sse_response(sse(chunk(finish="stop")))

    await collect(make_config(messages=[{"role": "assistant", "content": "a"}]), handler)
    body = json.loads(requests[0].content)
    assert "reasoning_effort" not in body
    assert body["messages"] == [{"role": "assistant", "content": "a"}]


async def test_raw_argument_text_is_sent_unchanged() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return sse_response(sse(chunk(finish="stop")))

    raw = '{ "city":"Paris" '  # even malformed JSON is sent back as the model produced it
    config = make_config(
        messages=[
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": raw}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "rain"},
        ]
    )
    await collect(config, handler)
    assert json.loads(requests[0].content)["messages"][0]["tool_calls"][0]["function"]["arguments"] == raw


# --- The streamer ------------------------------------------------------------------------------


def streamer(handler: Handler, **settings: Any) -> ChatCompletionsStreamer:
    return ChatCompletionsStreamer(mock_client(handler), BASE_URL, RequestSettings(model="test-model", **settings))


HI = [UserMessage(role="user", content="hi")]


async def test_streamer_sends_the_system_message_first_then_the_messages() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return sse_response(sse(chunk(content="Hello", finish="stop")))

    events = [e async for e in streamer(handler)(system_message="Be brief.", messages=HI)]

    assert json.loads(requests[0].content) == {
        "model": "test-model",
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}],
        "stream": True,
    }
    assert [type(e) for e in events] == [TextDelta, Message, Finish]


async def test_streamer_sends_no_system_message_when_none_is_given() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return sse_response(sse(chunk(finish="stop")))

    [e async for e in streamer(handler)(system_message=None, messages=HI)]

    assert json.loads(requests[0].content)["messages"] == [{"role": "user", "content": "hi"}]


async def test_streamer_sends_its_settings_and_the_calls_tools() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return sse_response(sse(chunk(finish="stop")))

    model = streamer(handler, temperature=0.5, tool_choice="auto", extra_body={"thinking": {"type": "enabled"}})
    tool = Tool.model_validate(WEATHER_TOOL)
    [e async for e in model(system_message=None, messages=HI, tools=[tool])]

    body = json.loads(requests[0].content)
    assert body["temperature"] == 0.5
    assert body["tool_choice"] == "auto"
    assert body["thinking"] == {"type": "enabled"}
    assert [t["function"]["name"] for t in body["tools"]] == ["get_weather"]


async def test_streamer_reuses_one_client_and_aclose_closes_it() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return sse_response(sse(chunk(finish="stop")))

    model = streamer(handler)
    for _ in range(2):
        [e async for e in model(system_message=None, messages=HI)]
    await model.aclose()

    assert len(requests) == 2
    assert model._client.is_closed()


async def test_streamer_sends_an_empty_conversation_as_given() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return sse_response(sse(chunk(finish="stop")))

    [e async for e in streamer(handler)(system_message=None, messages=[])]
    [e async for e in streamer(handler)(system_message="", messages=[])]

    assert json.loads(requests[0].content)["messages"] == []
    assert json.loads(requests[1].content)["messages"] == [{"role": "system", "content": ""}]


async def test_streamer_errors_name_its_base_url() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(401, json={"error": {"message": "bad key"}})

    with pytest.raises(ChatCompletionsError, match=rf"^{BASE_URL}: HTTP 401: bad key$"):
        [e async for e in streamer(handler)(system_message=None, messages=HI)]


async def test_factory_builds_the_client_and_settings() -> None:
    model = chat_completions_streamer(
        base_url=HttpUrl(BASE_URL),
        api_key=SecretStr("factory-key"),
        model="glm-5.4",
        timeout=5,
        max_retries=0,
        reasoning_effort="low",
        stream_options=StreamOptions(include_usage=True),
    )
    try:
        assert model._client.api_key == "factory-key"
        assert str(model._client.base_url).rstrip("/") == BASE_URL
        assert (model._client.timeout, model._client.max_retries) == (5, 0)
        assert model._settings.model == "glm-5.4"
        assert model._settings.reasoning_effort == "low"
        assert model._settings.temperature is None
        assert model._settings.extra_body == {}
    finally:
        await model.aclose()

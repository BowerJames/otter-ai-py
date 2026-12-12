import json
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic
from pydantic import HttpUrl, SecretStr

from otter_anthropic_messages.config import AssistantMessage, ClientConfig, RequestConfig, StreamConfig
from otter_anthropic_messages.events import (
    Finish,
    Message,
    ReplyMessage,
    ReplyText,
    ReplyThinking,
    ReplyToolUse,
    StreamEvent,
    TextDelta,
    ThinkingDelta,
    ToolUse,
    ToolUseDelta,
    Usage,
)
from otter_anthropic_messages.config import RequestSettings, ThinkingEnabled, Tool, UserMessage
from otter_anthropic_messages.service import (
    AnthropicMessagesError,
    AnthropicMessagesStreamer,
    anthropic_messages_streamer,
    make_client,
    stream,
)

FIXTURES = Path(__file__).parent / "fixtures"
BASE_URL = "https://llm.test"

Handler = Callable[[httpx2.Request], httpx2.Response]


def make_config(**request: Any) -> StreamConfig:
    return StreamConfig(
        client=ClientConfig(base_url=HttpUrl(BASE_URL), api_key=SecretStr("config-key")),
        request=RequestConfig.model_validate(
            {"model": "test-model", "max_tokens": 1000, "messages": [{"role": "user", "content": "hi"}], **request}
        ),
    )


def mock_client(handler: Handler) -> AsyncAnthropic:
    transport = httpx2.MockTransport(handler)
    return AsyncAnthropic(
        base_url=BASE_URL, api_key="test-key", max_retries=0, http_client=httpx2.AsyncClient(transport=transport)
    )


def sse_response(body: bytes | AsyncIterator[bytes]) -> httpx2.Response:
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def replay(name: str, bodies: list[dict[str, Any]] | None = None) -> AsyncAnthropic:
    """A client answering every request with a recorded stream, keeping each request body."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        if bodies is not None:
            bodies.append(json.loads(request.content))
        return sse_response((FIXTURES / name).read_bytes())

    return mock_client(handler)


def sse(*events: dict[str, Any]) -> bytes:
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


def message_start() -> dict[str, Any]:
    return {"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "test-model", "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}}


def message_end(stop: str = "end_turn", **usage: Any) -> list[dict[str, Any]]:
    return [
        {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
         "usage": {"output_tokens": 1, **usage}},
        {"type": "message_stop"},
    ]


async def collect(config: StreamConfig, client: AsyncAnthropic) -> list[StreamEvent]:
    async with aclosing(stream(config, client=client)) as events:
        return [event async for event in events]


# --- recorded Z.ai streams -------------------------------------------------------------------


async def test_replays_recorded_tool_calls() -> None:
    events = await collect(make_config(), replay("zai_tool_use.sse"))

    deltas = [event for event in events if isinstance(event, ToolUseDelta)]
    assert deltas[0] == ToolUseDelta(index=0, id="call_be9eb599f9044b1a9fbd9e68", name="get_weather")
    assert "".join(d.partial_json for d in deltas if d.index == 1) == '{"city":"Tokyo"}'
    calls = [event for event in events if isinstance(event, ToolUse)]
    assert calls == [
        ToolUse(index=0, id="call_be9eb599f9044b1a9fbd9e68", name="get_weather", input={"city": "Paris"}),
        ToolUse(index=1, id="call_cbb0c8b9700b434bbd71e0aa", name="get_weather", input={"city": "Tokyo"}),
    ]
    assert events[-2] == Message(message=ReplyMessage(content=[
        ReplyToolUse(id="call_be9eb599f9044b1a9fbd9e68", name="get_weather", input={"city": "Paris"}),
        ReplyToolUse(id="call_cbb0c8b9700b434bbd71e0aa", name="get_weather", input={"city": "Tokyo"}),
    ]))
    assert events[-1] == Finish(
        reason="tool_use", usage=Usage(input_tokens=186, output_tokens=23, cache_read_input_tokens=0)
    )


async def test_replays_recorded_thinking_and_text() -> None:
    events = await collect(make_config(), replay("zai_thinking_text.sse"))

    thinking = "".join(event.text for event in events if isinstance(event, ThinkingDelta))
    text = "".join(event.text for event in events if isinstance(event, TextDelta))
    assert thinking == "Classic: ball = 0.05."
    assert text.startswith("The ball costs $0.05")
    message = next(event for event in events if isinstance(event, Message)).message
    assert message.content == [
        ReplyThinking(thinking=thinking, signature="wz7x/ZjW0Jul2pROhuIxEzWK3MmS6G6HQ91Sliws6QHgTlTTrAIcVNbgaqdGyg"),
        ReplyText(text=text),
    ]
    first_text = next(i for i, e in enumerate(events) if isinstance(e, TextDelta))
    assert all(isinstance(e, ThinkingDelta) for e in events[:first_text])


async def test_replays_a_recorded_cache_read() -> None:
    events = await collect(make_config(), replay("zai_cache_read.sse"))
    assert events[-1] == Finish(
        reason="end_turn", usage=Usage(input_tokens=53, output_tokens=3, cache_read_input_tokens=4416)
    )


async def test_message_event_continues_the_conversation_unchanged() -> None:
    """The `message` event is a valid assistant message, and goes back byte for byte."""
    events = await collect(make_config(), replay("zai_thinking_text.sse"))
    reply = next(event for event in events if isinstance(event, Message)).message
    assistant = AssistantMessage.model_validate(reply.model_dump())

    bodies: list[dict[str, Any]] = []
    follow_up = make_config(messages=[
        {"role": "user", "content": "hi"}, assistant.model_dump(exclude_none=True), {"role": "user", "content": "more"},
    ])
    await collect(follow_up, replay("zai_cache_read.sse", bodies))
    assert bodies[0]["messages"][1] == {"role": "assistant", "content": reply.model_dump()["content"]}


# --- the request -----------------------------------------------------------------------------


async def test_unset_fields_are_left_out_of_the_request() -> None:
    bodies: list[dict[str, Any]] = []
    await collect(make_config(), replay("zai_cache_read.sse", bodies))
    assert bodies[0] == {
        "model": "test-model", "max_tokens": 1000, "messages": [{"role": "user", "content": "hi"}], "stream": True,
    }


async def test_full_request_body() -> None:
    bodies: list[dict[str, Any]] = []
    config = make_config(
        system=[{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        tools=[{"name": "get_weather", "description": "Weather.", "input_schema": {"type": "object"},
                "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        tool_choice={"type": "auto", "disable_parallel_tool_use": True},
        max_tokens=2000,
        thinking={"type": "enabled", "budget_tokens": 1024},
        cache_control={"type": "ephemeral"},
        stop_sequences=["END"],
        extra_body={"temperature": 0.3},
        messages=[
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "t", "signature": "s"},
                {"type": "tool_use", "id": "c1", "name": "get_weather", "input": {"city": "Paris"}},
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "rain", "is_error": False}]},
        ],
    )
    await collect(config, replay("zai_cache_read.sse", bodies))
    body = bodies[0]
    assert body["system"] == [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
    assert body["tools"] == [{"name": "get_weather", "input_schema": {"type": "object"}, "description": "Weather.",
                              "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
    assert body["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["stop_sequences"] == ["END"]
    assert body["temperature"] == 0.3
    assert body["messages"][1]["content"][0] == {"type": "thinking", "thinking": "t", "signature": "s"}
    assert body["messages"][2]["content"] == [{"type": "tool_result", "tool_use_id": "c1", "content": "rain", "is_error": False}]


# --- errors and closing ----------------------------------------------------------------------


async def test_http_errors_carry_the_provider_message() -> None:
    recorded = json.loads((FIXTURES / "zai_unknown_model.json").read_text())
    client = mock_client(lambda _: httpx2.Response(recorded["status"], json=recorded["body"]))
    with pytest.raises(AnthropicMessagesError, match=r"https://llm.test/: HTTP 400: \[1211\]\[Unknown Model"):
        await collect(make_config(), client)


async def test_connection_errors_are_reported() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no route", request=request)

    with pytest.raises(AnthropicMessagesError, match="cannot reach https://llm.test/"):
        await collect(make_config(), mock_client(handler))


async def test_an_error_event_mid_stream_is_reported() -> None:
    body = sse(message_start(), {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
    with pytest.raises(AnthropicMessagesError, match="Overloaded"):
        await collect(make_config(), mock_client(lambda _: sse_response(body)))


async def test_unsupported_reply_blocks_are_refused() -> None:
    body = sse(
        message_start(),
        {"type": "content_block_start", "index": 0,
         "content_block": {"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {}}},
        {"type": "content_block_stop", "index": 0},
        *message_end(),
    )
    with pytest.raises(AnthropicMessagesError, match="server_tool_use block, which this package doesn't support"):
        await collect(make_config(), mock_client(lambda _: sse_response(body)))


async def test_cache_write_breakdown_is_reported() -> None:
    body = sse(
        message_start(),
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "content_block_stop", "index": 0},
        *message_end(input_tokens=5, cache_creation_input_tokens=900, cache_read_input_tokens=0),
    )
    events = await collect(make_config(), mock_client(lambda _: sse_response(body)))
    finish = events[-1]
    assert isinstance(finish, Finish) and finish.usage is not None
    assert (finish.usage.input_tokens, finish.usage.cache_creation_input_tokens) == (5, 900)


async def test_stopping_early_closes_the_http_response() -> None:
    responses: list[httpx2.Response] = []

    async def remember(response: httpx2.Response) -> None:
        responses.append(response)

    async def body() -> AsyncIterator[bytes]:
        yield (FIXTURES / "zai_thinking_text.sse").read_bytes().split(b"event: content_block_stop")[0]
        raise AssertionError("the stream was read past the point the caller stopped")

    transport = httpx2.MockTransport(lambda _: sse_response(body()))
    http = httpx2.AsyncClient(transport=transport, event_hooks={"response": [remember]})
    client = AsyncAnthropic(base_url=BASE_URL, api_key="k", max_retries=0, http_client=http)
    async with aclosing(stream(make_config(), client=client)) as events:
        async for event in events:
            assert isinstance(event, ThinkingDelta)
            break
    assert responses and responses[0].is_closed


async def test_make_client_uses_the_config() -> None:
    client = make_client(make_config().client)
    assert (str(client.base_url), client.api_key, client.max_retries) == ("https://llm.test/", "config-key", 2)
    await client.close()


# --- The streamer ------------------------------------------------------------------------------


def text_reply(text: str = "Hello") -> bytes:
    return sse(
        message_start(),
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        *message_end(),
    )


def recording(bodies: list[dict[str, Any]]) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return sse_response(text_reply())

    return handler


def streamer(handler: Handler, **settings: Any) -> AnthropicMessagesStreamer:
    return AnthropicMessagesStreamer(
        mock_client(handler), BASE_URL, RequestSettings.model_validate({"model": "test-model", "max_tokens": 1000, **settings})
    )


HI = [UserMessage(role="user", content="hi")]
WEATHER_TOOL = {"name": "get_weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}


async def test_streamer_sends_the_system_message_as_system() -> None:
    bodies: list[dict[str, Any]] = []
    events = [e async for e in streamer(recording(bodies))(system_message="Be brief.", messages=HI)]

    assert bodies[0]["system"] == "Be brief."
    assert bodies[0]["messages"] == [{"role": "user", "content": "hi"}]
    assert (bodies[0]["model"], bodies[0]["max_tokens"]) == ("test-model", 1000)
    assert [type(e) for e in events] == [TextDelta, Message, Finish]


async def test_streamer_sends_empty_values_as_given_and_none_not_at_all() -> None:
    bodies: list[dict[str, Any]] = []
    model = streamer(recording(bodies))
    [e async for e in model(system_message="", messages=[])]
    [e async for e in model(system_message=None, messages=HI)]

    assert bodies[0]["system"] == "" and bodies[0]["messages"] == []
    assert "system" not in bodies[1]


async def test_streamer_sends_its_settings_and_the_calls_tools() -> None:
    bodies: list[dict[str, Any]] = []
    model = streamer(
        recording(bodies),
        max_tokens=2048,
        thinking={"type": "enabled", "budget_tokens": 1024},
        cache_control={"type": "ephemeral", "ttl": "1h"},
        tool_choice={"type": "auto"},
        extra_body={"temperature": 0.5},
    )
    [e async for e in model(system_message=None, messages=HI, tools=[Tool.model_validate(WEATHER_TOOL)])]

    body = bodies[0]
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert body["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert body["tool_choice"] == {"type": "auto"}
    assert body["temperature"] == 0.5
    assert [tool["name"] for tool in body["tools"]] == ["get_weather"]


async def test_streamer_reuses_one_client_and_aclose_closes_it() -> None:
    bodies: list[dict[str, Any]] = []
    model = streamer(recording(bodies))
    for _ in range(2):
        [e async for e in model(system_message=None, messages=HI)]
    await model.aclose()

    assert len(bodies) == 2
    assert model._client.is_closed()


async def test_streamer_errors_name_its_base_url() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(400, json={"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}})

    with pytest.raises(AnthropicMessagesError, match=rf"^{BASE_URL}: HTTP 400: bad$"):
        [e async for e in streamer(handler)(system_message=None, messages=HI)]


async def test_factory_builds_the_client_and_settings() -> None:
    model = anthropic_messages_streamer(
        base_url=HttpUrl(BASE_URL),
        api_key=SecretStr("factory-key"),
        model="glm-5.4",
        max_tokens=4096,
        timeout=5,
        max_retries=0,
    )
    try:
        assert model._client.api_key == "factory-key"
        assert str(model._client.base_url).rstrip("/") == BASE_URL
        assert (model._client.timeout, model._client.max_retries) == (5, 0)
        assert (model._settings.model, model._settings.max_tokens) == ("glm-5.4", 4096)
        assert model._settings.thinking is None and model._settings.extra_body == {}
    finally:
        await model.aclose()


def test_factory_refuses_a_thinking_budget_at_or_above_max_tokens() -> None:
    with pytest.raises(ValueError, match="budget_tokens must be less than max_tokens"):
        anthropic_messages_streamer(
            base_url=HttpUrl(BASE_URL),
            api_key=SecretStr("k"),
            model="m",
            max_tokens=2048,
            thinking=ThinkingEnabled(type="enabled", budget_tokens=2048),
        )

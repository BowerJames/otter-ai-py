import json
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from otter_model_stream.config import AssistantMessage, StreamConfig
from otter_model_stream.events import (
    Finish,
    Message,
    ReasoningDelta,
    ReplyReasoning,
    ReplyToolCall,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolCallDelta,
)
from otter_model_stream.service import stream

FIXTURES = Path(__file__).parent / "fixtures"
BASE_URL = "https://llm.test"
CLIENT = {"base_url": BASE_URL, "api_key": "${MODEL_STREAM_TEST_KEY}"}
WEATHER = {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}

Handler = Callable[[httpx2.Request], httpx2.Response]


def chat_config(**fields: Any) -> StreamConfig:
    return StreamConfig.model_validate(
        {"model": {"protocol": "chat-completions", "client": CLIENT, "request": {"model": "m"}},
         "messages": [{"role": "user", "content": "hi"}], **fields}
    )


def anthropic_config(**fields: Any) -> StreamConfig:
    return StreamConfig.model_validate(
        {"model": {"protocol": "anthropic-messages", "client": CLIENT, "request": {"model": "m", "max_tokens": 4000}},
         "messages": [{"role": "user", "content": "hi"}], **fields}
    )


def recorder(fixture: str, bodies: list[dict[str, Any]]) -> Handler:
    """Answers every request with a recorded stream, keeping each request body."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=(FIXTURES / fixture).read_bytes()
        )

    return handler


def openai_client(handler: Handler) -> AsyncOpenAI:
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    return AsyncOpenAI(base_url=BASE_URL, api_key="k", max_retries=0, http_client=http)


def anthropic_client(handler: Handler) -> AsyncAnthropic:
    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    return AsyncAnthropic(base_url=BASE_URL, api_key="k", max_retries=0, http_client=http)


async def collect(config: StreamConfig, client: AsyncOpenAI | AsyncAnthropic) -> list[StreamEvent]:
    async with aclosing(stream(config, client=client)) as events:
        return [event async for event in events]


def of[T](events: list[StreamEvent], kind: type[T]) -> list[T]:
    return [event for event in events if isinstance(event, kind)]


async def test_chat_completions_stream_becomes_neutral_events() -> None:
    bodies: list[dict[str, Any]] = []
    client = openai_client(recorder("zai_reasoning_text_tool_calls.sse", bodies))
    events = await collect(chat_config(tools=[WEATHER]), client)

    calls = of(events, ToolCall)
    assert len(calls) == 3 and all(isinstance(call.arguments, str) for call in calls)
    assert of(events, ToolCallDelta)
    assert of(events, ReasoningDelta)
    assert of(events, TextDelta)
    [message] = of(events, Message)
    blocks = message.message.content
    assert isinstance(blocks[0], ReplyReasoning) and blocks[0].protocol == "chat-completions"
    assert blocks[0].text == "".join(event.text for event in of(events, ReasoningDelta))
    replied = [(block.id, block.arguments) for block in blocks if isinstance(block, ReplyToolCall)]
    assert replied == [(call.id, call.arguments) for call in calls]
    assert events[-2] is message
    finish = events[-1]
    assert isinstance(finish, Finish)
    assert (finish.reason, finish.provider_reason) == ("tool_calls", "tool_calls")
    assert bodies[0]["tools"][0]["function"]["name"] == "get_weather"


async def test_anthropic_stream_becomes_neutral_events() -> None:
    events = await collect(anthropic_config(tools=[WEATHER]), anthropic_client(recorder("zai_tool_use.sse", [])))
    calls = of(events, ToolCall)
    assert calls and all(isinstance(call.arguments, dict) for call in calls)
    assert of(events, ToolCallDelta)
    finish = events[-1]
    assert isinstance(finish, Finish)
    assert (finish.reason, finish.provider_reason) == ("tool_calls", "tool_use")


async def test_anthropic_reasoning_keeps_its_signature() -> None:
    events = await collect(anthropic_config(), anthropic_client(recorder("zai_thinking_text.sse", [])))
    [message] = of(events, Message)
    [reasoning] = [block for block in message.message.content if isinstance(block, ReplyReasoning)]
    assert reasoning.protocol == "anthropic-messages" and reasoning.signature
    assert reasoning.text == "".join(event.text for event in of(events, ReasoningDelta))


async def test_anthropic_usage_counts_the_whole_prompt() -> None:
    events = await collect(anthropic_config(), anthropic_client(recorder("zai_cache_read.sse", [])))
    finish = events[-1]
    assert isinstance(finish, Finish) and finish.usage is not None
    assert finish.usage.cache_read_tokens == 4416
    assert finish.usage.input_tokens == 53 + 4416


def _expected_anthropic(reply: dict[str, Any]) -> list[dict[str, Any]]:
    """What the anthropic adapter should send back for a neutral reply it produced."""
    blocks: list[dict[str, Any]] = []
    for block in reply["content"]:
        if block["type"] == "reasoning":
            blocks.append({"type": "thinking", "thinking": block["text"], "signature": block["signature"]})
        elif block["type"] == "text":
            blocks.append({"type": "text", "text": block["text"]})
        else:
            blocks.append({"type": "tool_use", "id": block["id"], "name": block["name"], "input": block["arguments"]})
    return blocks


@pytest.mark.parametrize(
    ("make", "client", "fixture"),
    [
        (chat_config, openai_client, "zai_reasoning_text_tool_calls.sse"),
        (anthropic_config, anthropic_client, "zai_thinking_text.sse"),
        (anthropic_config, anthropic_client, "zai_tool_use.sse"),
    ],
    ids=["chat-completions", "anthropic-thinking", "anthropic-tools"],
)
async def test_message_event_continues_the_conversation(make: Any, client: Any, fixture: str) -> None:
    """The message event is a valid assistant message, and goes back to its protocol unchanged."""
    events = await collect(make(tools=[WEATHER]), client(recorder(fixture, [])))
    [message] = of(events, Message)
    reply = message.message.model_dump(mode="json", exclude_none=True)
    assert isinstance(AssistantMessage.model_validate(reply), AssistantMessage)

    results = [
        {"role": "tool", "tool_call_id": block["id"], "content": "10 C"}
        for block in reply["content"]
        if block["type"] == "tool_call"
    ]
    bodies: list[dict[str, Any]] = []
    messages = [{"role": "user", "content": "hi"}, reply, *results]
    await collect(make(tools=[WEATHER], messages=messages), client(recorder(fixture, bodies)))

    sent = bodies[0]["messages"]
    if make is anthropic_config:
        assert sent[1] == {"role": "assistant", "content": _expected_anthropic(reply)}
        if results:
            assert [block["tool_use_id"] for block in sent[2]["content"]] == [r["tool_call_id"] for r in results]
    else:
        [reasoning, *_] = reply["content"]
        calls = [block for block in reply["content"] if block["type"] == "tool_call"]
        assert sent[1]["reasoning_content"] == reasoning["text"]
        assert [call["function"]["arguments"] for call in sent[1]["tool_calls"]] == [c["arguments"] for c in calls]


async def test_stopping_early_closes_the_http_response() -> None:
    responses: list[httpx2.Response] = []

    async def remember(response: httpx2.Response) -> None:
        responses.append(response)

    async def body() -> AsyncIterator[bytes]:
        yield (FIXTURES / "zai_thinking_text.sse").read_bytes().split(b"event: content_block_stop")[0]
        raise AssertionError("the stream was read past the point the caller stopped")

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body())

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(handler), event_hooks={"response": [remember]})
    client = AsyncAnthropic(base_url=BASE_URL, api_key="k", max_retries=0, http_client=http)
    async with aclosing(stream(anthropic_config(), client=client)) as events:
        async for event in events:
            assert isinstance(event, ReasoningDelta)
            break
    assert responses and responses[0].is_closed


async def test_wrong_client_for_the_protocol_is_a_bug() -> None:
    with pytest.raises(TypeError, match="AsyncOpenAI"):
        await collect(chat_config(), anthropic_client(recorder("zai_tool_use.sse", [])))

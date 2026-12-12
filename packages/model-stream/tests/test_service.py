import json
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from otter_anthropic_messages.config import RequestSettings as AnthropicSettings
from otter_anthropic_messages.service import AnthropicMessagesStreamer
from otter_chat_completions.config import RequestSettings as ChatSettings
from otter_chat_completions.service import ChatCompletionsStreamer
from otter_model_stream.config import AssistantMessage, StreamConfig, Tool, ToolMessage, UserMessage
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
from otter_model_stream.service import ConversationMessage, NeutralStreamer, neutral_streamer, stream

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


# --- neutral_streamer -------------------------------------------------------------------

CONVERSATION: list[ConversationMessage] = [
    UserMessage(role="user", content="Weather in Paris?"),
    AssistantMessage.model_validate(
        {"role": "assistant", "content": [{"type": "tool_call", "id": "c1", "name": "get_weather", "arguments": {"city": "Paris"}}]}
    ),
    ToolMessage(role="tool", tool_call_id="c1", content="Sunny"),
]


def chat_model(fixture: str, bodies: list[dict[str, Any]]) -> NeutralStreamer:
    client = openai_client(recorder(fixture, bodies))
    return neutral_streamer(ChatCompletionsStreamer(client, BASE_URL, ChatSettings(model="m")))


def anthropic_model(fixture: str, bodies: list[dict[str, Any]]) -> NeutralStreamer:
    client = anthropic_client(recorder(fixture, bodies))
    return neutral_streamer(AnthropicMessagesStreamer(client, BASE_URL, AnthropicSettings(model="m", max_tokens=4000)))


async def collect_turn(model: NeutralStreamer, **call: Any) -> list[StreamEvent]:
    async with aclosing(model(**call)) as events:
        return [event async for event in events]


async def test_chat_completions_streamer_speaks_the_neutral_conversation() -> None:
    bodies: list[dict[str, Any]] = []
    model = chat_model("zai_reasoning_text_tool_calls.sse", bodies)
    events = await collect_turn(
        model, system_message="Be brief.", messages=CONVERSATION, tools=[Tool.model_validate(WEATHER)]
    )
    sent = bodies[0]
    assert sent["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "Sunny"},
    ]
    assert sent["tools"] == [{"type": "function", "function": WEATHER}]
    assert any(isinstance(event, TextDelta) for event in events)
    assert isinstance(events[-1], Finish)
    replies = [event for event in events if isinstance(event, Message)]
    assert len(replies) == 1


async def test_anthropic_streamer_speaks_the_neutral_conversation() -> None:
    bodies: list[dict[str, Any]] = []
    model = anthropic_model("zai_tool_use.sse", bodies)
    events = await collect_turn(
        model, system_message="Be brief.", messages=CONVERSATION, tools=[Tool.model_validate(WEATHER)]
    )
    sent = bodies[0]
    assert sent["system"] == "Be brief."
    assert sent["messages"] == [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "get_weather", "input": {"city": "Paris"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "Sunny"}]},
    ]
    assert sent["tools"] == [
        {"name": "get_weather", "description": WEATHER["description"], "input_schema": WEATHER["parameters"]}
    ]
    (reply,) = [event for event in events if isinstance(event, Message)]
    assert any(isinstance(block, ReplyToolCall) for block in reply.message.content)
    assert isinstance(events[-1], Finish)


async def test_no_system_message_is_sent_as_none() -> None:
    bodies: list[dict[str, Any]] = []
    await collect_turn(chat_model("zai_reasoning_text_tool_calls.sse", bodies), system_message=None, messages=CONVERSATION[:1])
    assert [message["role"] for message in bodies[0]["messages"]] == ["user"]
    assert "tools" not in bodies[0]


async def test_closing_closes_the_streamer() -> None:
    closed: list[bool] = []

    class Streamer(ChatCompletionsStreamer):
        async def aclose(self) -> None:
            closed.append(True)

    model = neutral_streamer(Streamer(openai_client(recorder("zai_thinking_text.sse", [])), BASE_URL, ChatSettings(model="m")))
    await model.aclose()
    assert closed == [True]


def test_only_a_protocol_streamer_is_accepted_by_its_component() -> None:
    # neutral_streamer's parameter names the two protocol streamers; otter-dev checks it with isinstance.
    import typing

    from otter_model_stream import service

    hint = typing.get_type_hints(service.neutral_streamer, include_extras=True)["streamer"]
    assert set(typing.get_args(typing.get_args(hint)[0])) == {ChatCompletionsStreamer, AnthropicMessagesStreamer}


@pytest.mark.parametrize("fixture", ["zai_tool_use.sse"])
async def test_a_reply_continues_the_neutral_conversation(fixture: str) -> None:
    model = anthropic_model(fixture, [])
    (reply,) = [event for event in await collect_turn(model, system_message=None, messages=CONVERSATION[:1]) if isinstance(event, Message)]
    AssistantMessage.model_validate(reply.message.model_dump(mode="json", exclude_none=True))

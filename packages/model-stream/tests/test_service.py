import json
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from pydantic import TypeAdapter

import otter_anthropic_messages.events as am_events
from otter_anthropic_messages.config import RequestSettings as AnthropicSettings
from otter_anthropic_messages.service import AnthropicMessagesStreamer
from otter_chat_completions.config import RequestSettings as ChatSettings
from otter_chat_completions.service import ChatCompletionsStreamer
from otter_openai_responses.service import OpenAIResponsesStreamer
from otter_model_stream.config import Tool
from otter_model_stream.conversation import (
    AssistantMessage,
    ReasoningBlock,
    ToolCallBlock,
    ToolMessage,
    UserMessage,
)
from otter_model_stream.conversation import Message as ConversationEntry
from otter_model_stream.events import (
    AssistantMessageEvent,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
    ToolCallDelta,
)
from otter_model_stream.service import ConversationMessage, ModelStreamError, NeutralStreamer, neutral_streamer

FIXTURES = Path(__file__).parent / "fixtures"
BASE_URL = "https://llm.test"
WEATHER = {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}
TOOLS = [Tool.model_validate(WEATHER)]
CALL = {"type": "tool_call", "id": "c1", "name": "get_weather", "arguments": {"city": "Paris"}}
HI: list[ConversationMessage] = [UserMessage(role="user", content="hi")]
CONVERSATION_ADAPTER = TypeAdapter(list[ConversationEntry])

Handler = Callable[[httpx2.Request], httpx2.Response]


def conversation(*messages: dict[str, Any]) -> list[ConversationMessage]:
    return list(CONVERSATION_ADAPTER.validate_python(list(messages)))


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


def chat_model(fixture: str, bodies: list[dict[str, Any]]) -> NeutralStreamer:
    client = openai_client(recorder(fixture, bodies))
    return neutral_streamer(ChatCompletionsStreamer(client, BASE_URL, ChatSettings(model="m")))


def anthropic_model(fixture: str, bodies: list[dict[str, Any]]) -> NeutralStreamer:
    client = anthropic_client(recorder(fixture, bodies))
    return neutral_streamer(AnthropicMessagesStreamer(client, BASE_URL, AnthropicSettings(model="m", max_tokens=4000)))


async def collect_turn(model: NeutralStreamer, **call: Any) -> list[StreamEvent]:
    call.setdefault("system_message", None)
    async with aclosing(model(**call)) as events:
        return [event async for event in events]


def of[T](events: list[StreamEvent], kind: type[T]) -> list[T]:
    return [event for event in events if isinstance(event, kind)]


# --- protocol events become neutral events -----------------------------------------------


async def test_chat_completions_stream_becomes_neutral_events() -> None:
    bodies: list[dict[str, Any]] = []
    events = await collect_turn(chat_model("zai_reasoning_text_tool_calls.sse", bodies), messages=HI, tools=TOOLS)

    assert of(events, ToolCallDelta)
    assert of(events, ReasoningDelta)
    assert of(events, TextDelta)
    [message] = of(events, AssistantMessageEvent)
    assert message.message is not None
    blocks = message.message.blocks()
    assert isinstance(blocks[0], ReasoningBlock) and blocks[0].protocol == "chat-completions"
    assert blocks[0].text == "".join(event.text for event in of(events, ReasoningDelta))
    calls = message.message.tool_calls()
    assert len(calls) == 3 and all(isinstance(call.arguments, str) for call in calls)
    # a call is announced only in the message: no event of its own while the turn streams
    assert {event.type for event in events} == {"reasoning_delta", "text_delta", "tool_call_delta", "assistant_message"}
    assert events[-1] is message  # the turn's last event: the message, why it ended, and its usage
    assert (message.reason, message.provider_reason) == ("tool_calls", "tool_calls")
    assert message.usage is not None and message.usage.output_tokens > 0
    assert bodies[0]["tools"][0]["function"]["name"] == "get_weather"


async def test_anthropic_stream_becomes_neutral_events() -> None:
    events = await collect_turn(anthropic_model("zai_tool_use.sse", []), messages=HI, tools=TOOLS)
    assert of(events, ToolCallDelta)
    message = events[-1]
    assert isinstance(message, AssistantMessageEvent)
    assert message.message is not None
    calls = message.message.tool_calls()
    assert calls and all(isinstance(call.arguments, dict) for call in calls)
    assert "tool_call" not in {event.type for event in events}
    assert (message.reason, message.provider_reason) == ("tool_calls", "tool_use")


def replaying(*turns: list[am_events.StreamEvent]) -> NeutralStreamer:
    """A neutral streamer over a stand-in for anthropic-messages' streamer that plays fixed events."""
    played = iter(turns)

    async def stream(**_: Any) -> AsyncIterator[am_events.StreamEvent]:
        for event in next(played):
            yield event

    return NeutralStreamer(stream)  # type: ignore[arg-type]  # a stand-in: any non-chat streamer is anthropic's


async def test_the_message_leaves_out_empty_text_and_keeps_any_tool_name() -> None:
    """Anthropic can send an empty text block, and a model can name a tool anything: the message is
    still the conversation's own, so a loop can add it and answer the call."""
    reply = am_events.ReplyMessage(content=[
        am_events.ReplyText(text=""),
        am_events.ReplyToolUse(id="c1", name="files.read", input={}),
    ])
    model = replaying([am_events.Message(message=reply), am_events.Finish(reason="tool_use")])
    [event] = await collect_turn(model, messages=HI)

    assert isinstance(event, AssistantMessageEvent) and event.message is not None
    assert event.message.content == [ToolCallBlock(type="tool_call", id="c1", name="files.read", arguments={})]


async def test_a_turn_with_no_content_has_no_message() -> None:
    model = replaying([
        am_events.Message(message=am_events.ReplyMessage(content=[am_events.ReplyText(text="")])),
        am_events.Finish(reason="end_turn"),
    ])
    [event] = await collect_turn(model, messages=HI)
    assert event == AssistantMessageEvent(message=None, reason="stop", provider_reason="end_turn")


async def test_anthropic_reasoning_keeps_its_signature() -> None:
    events = await collect_turn(anthropic_model("zai_thinking_text.sse", []), messages=HI)
    [message] = of(events, AssistantMessageEvent)
    assert message.message is not None
    [reasoning] = [block for block in message.message.blocks() if isinstance(block, ReasoningBlock)]
    assert reasoning.protocol == "anthropic-messages" and reasoning.signature
    assert reasoning.text == "".join(event.text for event in of(events, ReasoningDelta))


async def test_anthropic_usage_counts_the_whole_prompt() -> None:
    events = await collect_turn(anthropic_model("zai_cache_read.sse", []), messages=HI)
    message = events[-1]
    assert isinstance(message, AssistantMessageEvent) and message.usage is not None
    assert message.usage.cache_read_tokens == 4416
    assert message.usage.input_tokens == 53 + 4416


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
    ("make", "fixture"),
    [
        (chat_model, "zai_reasoning_text_tool_calls.sse"),
        (anthropic_model, "zai_thinking_text.sse"),
        (anthropic_model, "zai_tool_use.sse"),
    ],
    ids=["chat-completions", "anthropic-thinking", "anthropic-tools"],
)
async def test_message_event_continues_the_conversation(make: Any, fixture: str) -> None:
    """The assistant_message event is a valid assistant message, and goes back to its protocol unchanged."""
    events = await collect_turn(make(fixture, []), messages=HI, tools=TOOLS)
    [message] = of(events, AssistantMessageEvent)
    assert message.message is not None
    reply = message.message.model_dump(mode="json", exclude_none=True)
    assert isinstance(AssistantMessage.model_validate(reply), AssistantMessage)

    results = [
        {"role": "tool", "tool_call_id": block["id"], "content": "10 C"}
        for block in reply["content"]
        if block["type"] == "tool_call"
    ]
    bodies: list[dict[str, Any]] = []
    messages = conversation({"role": "user", "content": "hi"}, reply, *results)
    await collect_turn(make(fixture, bodies), messages=messages, tools=TOOLS)

    sent = bodies[0]["messages"]
    if make is anthropic_model:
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
    model = neutral_streamer(AnthropicMessagesStreamer(client, BASE_URL, AnthropicSettings(model="m", max_tokens=4000)))
    async with aclosing(model(system_message=None, messages=HI)) as events:
        async for event in events:
            assert isinstance(event, ReasoningDelta)
            break
    assert responses and responses[0].is_closed


# --- the neutral conversation becomes each protocol's ------------------------------------


async def test_chat_conversion() -> None:
    bodies: list[dict[str, Any]] = []
    messages = conversation(
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [
            {"type": "reasoning", "text": "plain", "protocol": "chat-completions"},
            {"type": "reasoning", "text": "signed", "protocol": "anthropic-messages", "signature": "sig"},
            {"type": "text", "text": "Checking."},
            {**CALL, "arguments": '{"city":"Paris"}'},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "14 C", "is_error": True},
    )
    await collect_turn(chat_model("zai_reasoning_text_tool_calls.sse", bodies), system_message="Be brief.", messages=messages)
    sent = bodies[0]
    assert [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "tool"]
    assistant = sent["messages"][2]
    assert assistant["reasoning_content"] == "plain"  # signed reasoning belongs to another protocol
    assert assistant["content"] == "Checking."
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"city":"Paris"}'
    assert sent["messages"][3]["content"] == "Error: 14 C"


async def test_anthropic_conversion_groups_results() -> None:
    bodies: list[dict[str, Any]] = []
    messages = conversation(
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [
            {"type": "reasoning", "text": "plain", "protocol": "chat-completions"},
            {"type": "reasoning", "text": "signed", "protocol": "anthropic-messages", "signature": "sig"},
            {"type": "reasoning", "protocol": "anthropic-messages", "encrypted": "blob"},
            CALL,
            {**CALL, "id": "c2", "arguments": '{"city": "Tokyo"}'},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "14 C"},
        {"role": "tool", "tool_call_id": "c2", "content": "22 C", "is_error": False},
    )
    await collect_turn(
        anthropic_model("zai_tool_use.sse", bodies), messages=messages, tools=[Tool(name="get_weather")]
    )
    sent = bodies[0]
    assert sent["tools"][0]["input_schema"] == {"type": "object", "properties": {}}
    assistant, results = sent["messages"][1], sent["messages"][2]
    assert [b["type"] for b in assistant["content"]] == ["thinking", "redacted_thinking", "tool_use", "tool_use"]
    assert assistant["content"][3]["input"] == {"city": "Tokyo"}
    assert results["role"] == "user"
    assert [b["tool_use_id"] for b in results["content"]] == ["c1", "c2"]


async def test_assistant_message_with_only_foreign_reasoning_is_dropped_for_anthropic() -> None:
    bodies: list[dict[str, Any]] = []
    messages = conversation(
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [{"type": "reasoning", "text": "r", "protocol": "chat-completions"}]},
        {"role": "user", "content": "again"},
    )
    await collect_turn(anthropic_model("zai_tool_use.sse", bodies), messages=messages)
    assert [m["role"] for m in bodies[0]["messages"]] == ["user", "user"]


@pytest.mark.parametrize(("arguments", "message"), [("{oops", "not valid JSON"), ("[1]", "must be a JSON object")])
async def test_raw_arguments_must_be_a_json_object_for_anthropic(arguments: str, message: str) -> None:
    messages = conversation({"role": "user", "content": "q"}, {"role": "assistant", "content": [{**CALL, "arguments": arguments}]})
    with pytest.raises(ModelStreamError, match=message):
        await collect_turn(anthropic_model("zai_tool_use.sse", []), messages=messages)


# --- neutral_streamer -------------------------------------------------------------------

CONVERSATION: list[ConversationMessage] = [
    UserMessage(role="user", content="Weather in Paris?"),
    AssistantMessage.model_validate(
        {"role": "assistant", "content": [{"type": "tool_call", "id": "c1", "name": "get_weather", "arguments": {"city": "Paris"}}]}
    ),
    ToolMessage(role="tool", tool_call_id="c1", content="Sunny"),
]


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
    replies = [event for event in events if isinstance(event, AssistantMessageEvent)]
    assert len(replies) == 1 and events[-1] is replies[0]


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
    (reply,) = [event for event in events if isinstance(event, AssistantMessageEvent)]
    assert reply.message is not None and reply.message.tool_calls()
    assert events[-1] is reply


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
    # neutral_streamer's parameter names the protocol streamers; otter-dev checks it with isinstance.
    import typing

    from otter_model_stream import service

    hint = typing.get_type_hints(service.neutral_streamer, include_extras=True)["streamer"]
    assert set(typing.get_args(typing.get_args(hint)[0])) == {
        ChatCompletionsStreamer,
        AnthropicMessagesStreamer,
        OpenAIResponsesStreamer,
    }


@pytest.mark.parametrize("fixture", ["zai_tool_use.sse"])
async def test_a_reply_continues_the_neutral_conversation(fixture: str) -> None:
    model = anthropic_model(fixture, [])
    (reply,) = [event for event in await collect_turn(model, system_message=None, messages=CONVERSATION[:1]) if isinstance(event, AssistantMessageEvent)]
    assert isinstance(reply.message, AssistantMessage)  # the conversation's own type: no conversion

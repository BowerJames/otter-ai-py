"""Z.ai's real streams, recorded from its endpoints, through the models zai_coding_plan builds.

Each test builds a model the way a caller would, then swaps its transport for one that replays a
recording, so what is checked is Z.ai's own wire format read with Z.ai's settings, dialect and
origin.
"""

import json
from collections.abc import Callable
from contextlib import aclosing
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import SecretStr, TypeAdapter

from otter_anthropic_messages import service as anthropic_messages
from otter_chat_completions import service as chat_completions
from otter_chat_stream.conversation import Message, ReasoningBlock, TextBlock
from otter_chat_stream.events import AssistantMessageEvent, ReasoningDelta, StreamEvent, TextDelta, ToolCallDelta
from otter_chat_stream.service import ConversationMessage, Model
from otter_tools.config import Tool
from otter_tools.conversation import ToolCallBlock
from otter_zai_coding_plan.config import Protocol
from otter_zai_coding_plan.service import zai_coding_plan

FIXTURES = Path(__file__).parent / "fixtures"
KEY = SecretStr("stand-in-key")
MESSAGES = TypeAdapter(list[Message])
HI: list[ConversationMessage] = list(MESSAGES.validate_python([{"role": "user", "content": "hi"}]))
WEATHER = Tool.model_validate({
    "name": "get_weather",
    "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
})

Handler = Callable[[httpx2.Request], httpx2.Response]


def replaying(name: str) -> Handler:
    body = (FIXTURES / name).read_bytes()
    return lambda _: httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def recording(bodies: list[dict[str, Any]]) -> Handler:
    """Keeps each request's JSON and answers with an error: only what was sent matters."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(400, json={"error": {"message": "recorded"}})

    return handler


def zai_model(protocol: Protocol, handler: Handler) -> Any:
    """glm-5.4 over `protocol` as zai_coding_plan builds it, its requests going to `handler`."""
    made: Any = zai_coding_plan().chat_model("glm-5.4", protocol=protocol, api_key=KEY, thinking="low")
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    package = chat_completions if protocol == "chat-completions" else anthropic_messages
    made._transport = package.Transport(base_url=made._transport.base_url, api_key=KEY, max_retries=0, http_client=client)
    return made


async def collect(model: Model, messages: list[ConversationMessage] = HI, tools: list[Tool] | None = None) -> list[StreamEvent]:
    async with aclosing(model(system_message=None, messages=messages, tools=tools or ())) as events:
        return [event async for event in events]


def last(events: list[StreamEvent]) -> AssistantMessageEvent:
    event = events[-1]
    assert isinstance(event, AssistantMessageEvent)
    return event


def deltas(name: str) -> list[dict[str, Any]]:
    """The deltas of a recorded chat stream, as Z.ai sent them."""
    chunks = [
        json.loads(line.removeprefix("data: "))
        for line in (FIXTURES / name).read_text(encoding="utf-8").splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    return [chunk["choices"][0]["delta"] for chunk in chunks if chunk["choices"]]


async def sent_back(protocol: Protocol, reply: Any, *after: dict[str, Any]) -> Any:
    """The assistant message as the next request sends it, `reply` followed by `after`."""
    bodies: list[dict[str, Any]] = []
    history = [*HI, reply, *MESSAGES.validate_python(list(after))]
    error = chat_completions.ChatCompletionsError if protocol == "chat-completions" else anthropic_messages.AnthropicMessagesError
    with pytest.raises(error):
        await collect(zai_model(protocol, recording(bodies)), messages=history, tools=[WEATHER])
    return bodies[0]["messages"][1]


# --- chat-completions -----------------------------------------------------------------------


async def test_reasoning_comes_from_reasoning_content() -> None:
    events = await collect(zai_model("chat-completions", replaying("chat_reasoning.sse")))
    sent = deltas("chat_reasoning.sse")
    reasoning = "".join(event.text for event in events if isinstance(event, ReasoningDelta))
    text = "".join(event.text for event in events if isinstance(event, TextDelta))
    assert reasoning and reasoning == "".join(delta.get("reasoning_content") or "" for delta in sent)
    assert text and text == "".join(delta.get("content") or "" for delta in sent)
    event = last(events)
    assert event.message is not None
    assert event.message.blocks()[0] == ReasoningBlock(type="reasoning", text=reasoning, origin="zai-coding-plan/chat-completions")
    assert (event.reason, event.provider_reason) == ("stop", "stop")
    assert event.usage is not None and event.usage.reasoning_tokens is not None


@pytest.mark.parametrize("name", ["chat_tool_calls_buffered.sse", "chat_tool_calls_streamed.sse"])
async def test_tool_calls_are_assembled_from_zais_fragments(name: str) -> None:
    events = await collect(zai_model("chat-completions", replaying(name)), tools=[WEATHER])
    fragments = [event for event in events if isinstance(event, ToolCallDelta)]
    event = last(events)
    assert event.message is not None
    calls = event.message.tool_calls()
    assert [(call.name, json.loads(str(call.arguments))) for call in calls] == [
        ("get_weather", {"city": "Paris"}),
        ("get_weather", {"city": "Tokyo"}),
    ]
    for number, call in enumerate(calls):
        own = [fragment for fragment in fragments if fragment.index == number]
        assert (own[0].id, own[0].name) == (call.id, call.name)
        assert "".join(fragment.arguments for fragment in own) == call.arguments
    assert (event.reason, event.provider_reason) == ("tool_calls", "tool_calls")


async def test_reasoning_text_and_calls_go_back_as_zai_sent_them() -> None:
    events = await collect(zai_model("chat-completions", replaying("chat_reasoning_text_tool_calls.sse")), tools=[WEATHER])
    reply = last(events).message
    assert reply is not None
    blocks = reply.blocks()
    assert [block.type for block in blocks] == ["reasoning", "text", "tool_call", "tool_call", "tool_call"]
    results = [{"role": "tool", "tool_call_id": call.id, "content": "10°C"} for call in reply.tool_calls()]
    sent = await sent_back("chat-completions", reply, *results)
    assert sent["reasoning_content"] == next(block.text for block in blocks if isinstance(block, ReasoningBlock))
    assert sent["content"] == next(block.text for block in blocks if isinstance(block, TextBlock))
    assert [call["function"]["arguments"] for call in sent["tool_calls"]] == [
        call.arguments for call in blocks if isinstance(call, ToolCallBlock)
    ]


# --- anthropic-messages ---------------------------------------------------------------------


async def test_an_unknown_model_carries_zais_own_message() -> None:
    recorded = json.loads((FIXTURES / "messages_unknown_model.json").read_text())
    model = zai_model("anthropic-messages", lambda _: httpx2.Response(recorded["status"], json=recorded["body"]))
    with pytest.raises(anthropic_messages.AnthropicMessagesError, match=r": HTTP 400: \[1211\]\[Unknown Model") as raised:
        await collect(model)
    assert "stand-in-key" not in str(raised.value)


async def test_tool_use_becomes_calls_with_parsed_input() -> None:
    events = await collect(zai_model("anthropic-messages", replaying("messages_tool_use.sse")), tools=[WEATHER])
    assert [event for event in events if isinstance(event, ToolCallDelta)]
    event = last(events)
    assert event.message is not None
    calls = event.message.tool_calls()
    assert calls and all(isinstance(call.arguments, dict) for call in calls)
    assert (event.reason, event.provider_reason) == ("tool_calls", "tool_use")


async def test_signed_thinking_goes_back_to_zai() -> None:
    events = await collect(zai_model("anthropic-messages", replaying("messages_thinking_text.sse")))
    reply = last(events).message
    assert reply is not None
    [reasoning, text] = reply.blocks()
    assert isinstance(reasoning, ReasoningBlock) and isinstance(text, TextBlock)
    assert reasoning.origin == "zai-coding-plan/anthropic-messages" and reasoning.signature
    assert reasoning.text == "".join(event.text for event in events if isinstance(event, ReasoningDelta))
    sent = await sent_back("anthropic-messages", reply, {"role": "user", "content": "more"})
    assert sent == {"role": "assistant", "content": [
        {"type": "thinking", "thinking": reasoning.text, "signature": reasoning.signature},
        {"type": "text", "text": text.text},
    ]}


async def test_a_cache_read_counts_in_the_whole_prompt() -> None:
    usage = last(await collect(zai_model("anthropic-messages", replaying("messages_cache_read.sse")))).usage
    assert usage is not None
    assert usage.cache_read_tokens == 4416
    assert usage.input_tokens == 53 + 4416

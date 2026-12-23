"""model-stream over openai-responses: the neutral conversation as input items, and the protocol's
events as neutral ones."""

import json
from contextlib import aclosing
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI
from pydantic import TypeAdapter, ValidationError

from otter_model_stream.config import Tool
from otter_model_stream.conversation import AssistantMessage, Message as ConversationEntry, ReasoningBlock, TextBlock, ToolCallBlock
from otter_model_stream.events import AssistantMessageEvent, ReasoningDelta, StreamEvent, TextDelta, ToolCallDelta, Usage
from otter_model_stream.service import ConversationMessage, NeutralStreamer, neutral_streamer
from otter_openai_responses.config import RequestSettings
from otter_openai_responses.service import OpenAIResponsesStreamer

BASE_URL = "https://llm.test/v1"
ENTRIES = TypeAdapter(list[ConversationEntry])
LOCKER = Tool.model_validate(
    {"name": "locker_code", "description": "Look up a locker.",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}
)
USAGE = {"input_tokens": 20, "input_tokens_details": {"cached_tokens": 8, "cache_write_tokens": 12},
         "output_tokens": 10, "output_tokens_details": {"reasoning_tokens": 4}, "total_tokens": 30}
REASONING = {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Need Ada's code."}],
             "encrypted_content": "enc-1"}
CALL = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "locker_code", "arguments": '{"name":"Ada"}'}


def text(value: str) -> dict[str, Any]:
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": value, "annotations": []}]}


def turn(*items: dict[str, Any], status: str = "completed", reason: str | None = None) -> bytes:
    """A turn as the API streams it, with each item's deltas, in a single delta each."""
    events: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        events.append({"type": "response.output_item.added", "output_index": index,
                       "item": {**item, "summary": [], "arguments": "", "content": []}})
        if item["type"] == "message":
            events.append({"type": "response.output_text.delta", "item_id": item["id"], "output_index": index,
                           "content_index": 0, "delta": item["content"][0]["text"], "logprobs": []})
        elif item["type"] == "function_call":
            events.append({"type": "response.function_call_arguments.delta", "item_id": item["id"],
                           "output_index": index, "delta": item["arguments"]})
        elif item["type"] == "reasoning":
            for part in item["summary"]:
                events.append({"type": "response.reasoning_summary_text.delta", "item_id": item["id"],
                               "output_index": index, "summary_index": 0, "delta": part["text"]})
        events.append({"type": "response.output_item.done", "output_index": index, "item": item})
    response = {"id": "resp_1", "object": "response", "created_at": 0, "model": "m", "status": status,
                "output": list(items), "usage": USAGE, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
                "incomplete_details": {"reason": reason} if reason else None}
    events.append({"type": f"response.{status}", "response": response})
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps({**event, 'sequence_number': number})}\n\n"
        for number, event in enumerate(events)
    ).encode()


def model(turns: list[bytes], bodies: list[dict[str, Any]]) -> NeutralStreamer:
    """A neutral model over openai-responses, answering request n with turns[n], keeping each body."""
    played = iter(turns)

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=next(played))

    client = AsyncOpenAI(
        base_url=BASE_URL, api_key="k", max_retries=0, http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    )
    return neutral_streamer(OpenAIResponsesStreamer(client, BASE_URL, RequestSettings(model="m")))


async def collect(streamer: NeutralStreamer, messages: list[ConversationMessage], **call: Any) -> list[StreamEvent]:
    call.setdefault("system_message", None)
    async with aclosing(streamer(messages=messages, **call)) as events:
        return [event async for event in events]


def conversation(*messages: dict[str, Any]) -> list[ConversationMessage]:
    return list(ENTRIES.validate_python(list(messages)))


HI = conversation({"role": "user", "content": "What is Ada's locker code?"})


# --- events ----------------------------------------------------------------------------------


async def test_a_turn_that_reasons_and_calls_a_tool_becomes_neutral_events() -> None:
    events = await collect(model([turn(REASONING, CALL)], []), HI, tools=[LOCKER])
    assert events[:4] == [
        ReasoningDelta(text="Need Ada's code."),
        ToolCallDelta(index=0, id="call_1", name="locker_code"),
        ToolCallDelta(index=0, arguments='{"name":"Ada"}'),
        AssistantMessageEvent(
            message=AssistantMessage(
                role="assistant",
                content=[
                    ReasoningBlock(type="reasoning", text="Need Ada's code.", protocol="openai-responses", id="rs_1",
                                   encrypted="enc-1"),
                    ToolCallBlock(type="tool_call", id="call_1", name="locker_code", arguments='{"name":"Ada"}'),
                ],
            ),
            reason="tool_calls",
            provider_reason="completed",
            usage=Usage(input_tokens=20, output_tokens=10, cache_read_tokens=8, cache_write_tokens=12, reasoning_tokens=4),
        ),
    ]
    assert len(events) == 4


async def test_a_turn_without_calls_stops() -> None:
    events = await collect(model([turn(text("4711"))], []), HI)
    assert events[0] == TextDelta(text="4711")
    assert isinstance(events[-1], AssistantMessageEvent)
    assert events[-1].message == AssistantMessage(role="assistant", content=[TextBlock(type="text", text="4711")])
    assert (events[-1].reason, events[-1].provider_reason) == ("stop", "completed")


@pytest.mark.parametrize(
    ("reason", "neutral"), [("max_output_tokens", "length"), ("content_filter", "refusal"), ("something_new", "other")]
)
async def test_an_incomplete_turn_says_why(reason: str, neutral: str) -> None:
    events = await collect(model([turn(text("47"), status="incomplete", reason=reason)], []), HI)
    assert isinstance(events[-1], AssistantMessageEvent)
    assert (events[-1].reason, events[-1].provider_reason) == (neutral, reason)


async def test_reasoning_without_a_summary_keeps_its_id_and_encryption() -> None:
    bare = {"type": "reasoning", "id": "rs_9", "summary": [], "encrypted_content": "enc-9"}
    events = await collect(model([turn(bare, text("Hi"))], []), HI)
    assert isinstance(events[-1], AssistantMessageEvent) and events[-1].message is not None
    assert events[-1].message.blocks()[0] == ReasoningBlock(
        type="reasoning", text="", protocol="openai-responses", id="rs_9", encrypted="enc-9"
    )


# --- the request -----------------------------------------------------------------------------


async def test_the_conversation_becomes_input_items_in_order() -> None:
    bodies: list[dict[str, Any]] = []
    history = conversation(
        {"role": "user", "content": "Hello?"},
        {"role": "assistant", "content": [
            {"type": "reasoning", "text": "Thinking.", "protocol": "anthropic-messages", "signature": "sig-1"},
            {"type": "text", "text": "Hello."},
        ]},
        {"role": "user", "content": "What is Ada's locker code?"},
        {"role": "assistant", "content": [
            {"type": "reasoning", "text": "Plain reasoning, from chat-completions.", "protocol": "chat-completions"},
            {"type": "reasoning", "text": "Need Ada's code.", "protocol": "openai-responses", "id": "rs_1", "encrypted": "enc-1"},
            {"type": "reasoning", "text": "No id: can't go back.", "protocol": "openai-responses", "encrypted": "enc-2"},
            {"type": "tool_call", "id": "call_1", "name": "locker_code", "arguments": '{"name":"Ada"}'},
            {"type": "tool_call", "id": "call_2", "name": "locker_code", "arguments": {"name": "Bob"}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "4711"},
        {"role": "tool", "tool_call_id": "call_2", "content": "No locker for 'Bob'.", "is_error": True},
        {"role": "assistant", "content": "4711"},
        {"role": "user", "content": "Thanks"},
    )
    await collect(model([turn(text("You're welcome."))], bodies), history, system_message="Answer briefly.", tools=[LOCKER])
    body = bodies[0]
    assert body["instructions"] == "Answer briefly."
    assert body["tools"] == [{"type": "function", "name": "locker_code", "description": "Look up a locker.",
                              "parameters": LOCKER.parameters, "strict": False}]
    assert body["input"] == [
        {"type": "message", "role": "user", "content": "Hello?"},
        {"type": "message", "role": "assistant", "content": "Hello."},
        {"type": "message", "role": "user", "content": "What is Ada's locker code?"},
        {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Need Ada's code."}],
         "encrypted_content": "enc-1"},
        {"type": "function_call", "call_id": "call_1", "name": "locker_code", "arguments": '{"name":"Ada"}'},
        {"type": "function_call", "call_id": "call_2", "name": "locker_code", "arguments": '{"name": "Bob"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "4711"},
        {"type": "function_call_output", "call_id": "call_2", "output": "Error: No locker for 'Bob'."},
        {"type": "message", "role": "assistant", "content": "4711"},
        {"type": "message", "role": "user", "content": "Thanks"},
    ]


async def test_a_turns_message_continues_the_conversation() -> None:
    bodies: list[dict[str, Any]] = []
    streamer = model([turn(REASONING, CALL), turn(text("4711"))], bodies)
    first = await collect(streamer, HI, tools=[LOCKER])
    assert isinstance(first[-1], AssistantMessageEvent) and first[-1].message is not None
    following = [*HI, first[-1].message, *conversation({"role": "tool", "tool_call_id": "call_1", "content": "4711"})]
    await collect(streamer, following, tools=[LOCKER])
    assert bodies[1]["input"][1:] == [
        {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Need Ada's code."}],
         "encrypted_content": "enc-1"},
        {"type": "function_call", "call_id": "call_1", "name": "locker_code", "arguments": '{"name":"Ada"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "4711"},
    ]


async def test_no_system_message_sends_no_instructions() -> None:
    bodies: list[dict[str, Any]] = []
    await collect(model([turn(text("Hi"))], bodies), HI)
    assert "instructions" not in bodies[0]


def test_a_reasoning_id_must_name_its_protocol() -> None:
    with pytest.raises(ValidationError, match="must say which protocol produced it"):
        ReasoningBlock(type="reasoning", id="rs_1")

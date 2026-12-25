import json
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from typing import Any

import httpx2
import pytest
from pydantic import HttpUrl, SecretStr, TypeAdapter

from otter_model_stream.conversation import AssistantMessage, Message, ReasoningBlock, TextBlock
from otter_model_stream.events import AssistantMessageEvent, ReasoningDelta, StreamEvent, TextDelta, ToolCallDelta, Usage
from otter_model_stream.service import ConversationMessage
from otter_openai_responses.config import JsonObject
from otter_openai_responses.service import OpenAIResponsesError, OpenAIResponsesModel, Transport, openai_responses_model
from otter_tools.config import Tool
from otter_tools.conversation import ToolCallBlock

BASE_URL = "https://llm.test/v1"
ORIGIN = "test/openai-responses"
MESSAGES = TypeAdapter(list[Message])
HI: list[ConversationMessage] = list(MESSAGES.validate_python([{"role": "user", "content": "What is Ada's locker code?"}]))
LOCKER = Tool.model_validate(
    {"name": "locker_code", "description": "Look up a locker.",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}
)
USAGE = {"input_tokens": 20, "input_tokens_details": {"cached_tokens": 8, "cache_write_tokens": 12},
         "output_tokens": 10, "output_tokens_details": {"reasoning_tokens": 4}, "total_tokens": 30}

Handler = Callable[[httpx2.Request], httpx2.Response]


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


def sse(*events: dict[str, Any]) -> bytes:
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps({**event, 'sequence_number': number})}\n\n"
        for number, event in enumerate(events)
    ).encode()


def turn_events(*items: dict[str, Any], status: str = "completed", reason: str | None = None, usage: Any = USAGE) -> list[dict[str, Any]]:
    """A turn's events as the API streams them: each item added, its deltas, done, then the end."""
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
    return events


def turn(*items: dict[str, Any], **end: Any) -> bytes:
    return sse(*turn_events(*items, **end))


def sse_response(body: bytes | AsyncIterator[bytes]) -> httpx2.Response:
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def transport(handler: Handler, **http: Any) -> Transport:
    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler), **http)
    return Transport(base_url=BASE_URL, api_key=SecretStr("test-key"), max_retries=0, http_client=client)


def model(handler: Handler, **settings: Any) -> OpenAIResponsesModel:
    return OpenAIResponsesModel(transport(handler), settings={"model": "test-model", **settings}, origin=ORIGIN)


def playing(bodies: list[dict[str, Any]], *turns: bytes) -> Handler:
    """Answers request n with turns[n], keeping each body."""
    played = iter(turns)

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return sse_response(next(played))

    return handler


async def collect(
    responses_model: OpenAIResponsesModel, messages: Any = None, tools: Any = (), system_message: str | None = None
) -> list[StreamEvent]:
    conversation = messages if messages is not None else HI
    async with aclosing(responses_model(system_message=system_message, messages=conversation, tools=tools)) as events:
        return [event async for event in events]


def conversation(*messages: dict[str, Any]) -> list[ConversationMessage]:
    return list(MESSAGES.validate_python(list(messages)))


def last(events: list[StreamEvent]) -> AssistantMessageEvent:
    event = events[-1]
    assert isinstance(event, AssistantMessageEvent)
    return event


def answering(body: bytes) -> Handler:
    return lambda _: sse_response(body)


# --- The transport ---------------------------------------------------------------------------


async def test_the_transport_sends_the_body_exactly_and_yields_each_event_as_sent() -> None:
    bodies: list[dict[str, Any]] = []
    sent = [{**event, "sequence_number": number} for number, event in enumerate(
        [*turn_events(text_item("Hi"))[:2], {"type": "response.vendor_note", "note": [1, None]}]
    )]
    body: JsonObject = {"model": "m", "input": [{"type": "message", "role": "user", "content": "hi"}], "stream": True,
                        "store": False, "include": ["reasoning.encrypted_content"], "prompt_cache_key": "k-1",
                        "reasoning": {"effort": "low"}}
    raw = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in sent).encode()
    link = transport(playing(bodies, raw))
    async with aclosing(link.stream(body)) as stream:
        received = [data async for data in stream]
    assert bodies == [body]
    assert received == sent


async def test_an_http_error_carries_the_apis_message_and_never_the_key() -> None:
    with pytest.raises(OpenAIResponsesError, match=f"^{BASE_URL}: HTTP 400: Unknown parameter.$") as raised:
        await collect(model(lambda _: httpx2.Response(400, json={"error": {"message": "Unknown parameter."}})))
    assert "test-key" not in str(raised.value)


async def test_an_http_error_with_a_plain_text_body() -> None:
    with pytest.raises(OpenAIResponsesError, match=r"HTTP 502: bad gateway$"):
        await collect(model(lambda _: httpx2.Response(502, text="bad gateway")))


async def test_a_connection_error_names_the_endpoint() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    with pytest.raises(OpenAIResponsesError, match=f"^cannot reach {BASE_URL}: "):
        await collect(model(refuse))


async def test_a_failed_response_is_an_error() -> None:
    failed = {"type": "response.failed", "response": {
        "id": "resp_1", "object": "response", "created_at": 0, "model": "test-model", "output": [], "status": "failed",
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "error": {"code": "server_error", "message": "The model failed."}}}
    with pytest.raises(OpenAIResponsesError, match=f"^{BASE_URL}: server_error: The model failed.$"):
        await collect(model(answering(sse(failed))))


async def test_an_error_event_is_an_error() -> None:
    error = {"type": "error", "code": "rate_limit_exceeded", "message": "Slow down.", "param": None}
    with pytest.raises(OpenAIResponsesError, match=f"^{BASE_URL}: rate_limit_exceeded: Slow down.$"):
        await collect(model(answering(sse(error))))


async def test_stopping_early_closes_the_http_response() -> None:
    responses: list[httpx2.Response] = []

    async def record(response: httpx2.Response) -> None:
        responses.append(response)

    whole = turn(text_item("first"))

    async def body() -> AsyncIterator[bytes]:
        yield whole.split(b"event: response.output_item.done")[0]
        raise AssertionError("the stream was read past the point the caller stopped")

    responses_model = OpenAIResponsesModel(
        transport(lambda _: sse_response(body()), event_hooks={"response": [record]}), settings={"model": "m"}, origin=ORIGIN
    )
    async with aclosing(responses_model(system_message=None, messages=HI)) as events:
        async for event in events:
            assert event == TextDelta(text="first")
            break
    assert responses and responses[0].is_closed


async def test_the_model_reuses_one_client_and_aclose_closes_it() -> None:
    bodies: list[dict[str, Any]] = []
    responses_model = model(playing(bodies, turn(text_item("a")), turn(text_item("b"))))
    for _ in range(2):
        await collect(responses_model)
    await responses_model.aclose()
    assert len(bodies) == 2
    assert responses_model._transport._client.is_closed()


# --- The stream ------------------------------------------------------------------------------


async def test_a_turn_that_reasons_and_calls_a_tool() -> None:
    events = await collect(model(answering(turn(reasoning_item(["Need Ada's code."]), call_item("call_1", '{"name":"Ada"}')))), tools=[LOCKER])
    assert events == [
        ReasoningDelta(text="Need Ada's code."),
        ToolCallDelta(index=0, id="call_1", name="locker_code"),
        ToolCallDelta(index=0, arguments='{"nam'),
        ToolCallDelta(index=0, arguments='e":"Ada"}'),
        AssistantMessageEvent(
            message=AssistantMessage(role="assistant", content=[
                ReasoningBlock(type="reasoning", text="Need Ada's code.", origin=ORIGIN, id="rs_1", encrypted="enc-1"),
                ToolCallBlock(type="tool_call", id="call_1", name="locker_code", arguments='{"name":"Ada"}'),
            ]),
            reason="tool_calls",
            provider_reason="completed",
            usage=Usage(input_tokens=20, output_tokens=10, cache_read_tokens=8, cache_write_tokens=12, reasoning_tokens=4),
        ),
    ]


async def test_a_turn_without_calls_stops() -> None:
    event = last(await collect(model(answering(turn(text_item("4711"))))))
    assert event.message == AssistantMessage(role="assistant", content=[TextBlock(type="text", text="4711")])
    assert (event.reason, event.provider_reason) == ("stop", "completed")


async def test_summary_parts_are_kept_apart_by_a_paragraph() -> None:
    events = await collect(model(answering(turn(reasoning_item(["First.", "Second."]), text_item("Hi")))))
    assert [e for e in events if isinstance(e, ReasoningDelta)] == [ReasoningDelta(text="First."), ReasoningDelta(text="\n\nSecond.")]
    message = last(events).message
    assert message is not None and message.blocks()[0] == ReasoningBlock(
        type="reasoning", text="First.\n\nSecond.", origin=ORIGIN, id="rs_1", encrypted="enc-1"
    )


async def test_calls_are_numbered_in_the_order_made_whatever_else_comes_between() -> None:
    body = turn(
        call_item("call_a", "{}", item_id="fc_a"),
        reasoning_item([], encrypted=None, item_id="rs_2"),
        call_item("call_b", '{"x":1}', name="other", item_id="fc_b"),
    )
    events = await collect(model(answering(body)))
    assert {e.index for e in events if isinstance(e, ToolCallDelta) and e.id == "call_b"} == {1}
    message = last(events).message
    assert message is not None
    assert [block.type for block in message.blocks()] == ["tool_call", "reasoning", "tool_call"]


@pytest.mark.parametrize(
    ("reason", "neutral"), [("max_output_tokens", "length"), ("content_filter", "refusal"), ("something_new", "other")]
)
async def test_an_incomplete_turn_says_why(reason: str, neutral: str) -> None:
    event = last(await collect(model(answering(turn(text_item("47"), status="incomplete", reason=reason)))))
    assert (event.reason, event.provider_reason) == (neutral, reason)


async def test_reasoning_without_a_summary_keeps_its_id_and_encryption() -> None:
    message = last(await collect(model(answering(turn(reasoning_item([], encrypted="enc-9", item_id="rs_9"), text_item("Hi")))))).message
    assert message is not None
    assert message.blocks()[0] == ReasoningBlock(type="reasoning", text="", origin=ORIGIN, id="rs_9", encrypted="enc-9")


async def test_items_of_the_apis_own_tools_and_unknown_events_are_left_out() -> None:
    search = {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search", "query": "x"}}
    events = turn_events(search, text_item("Found it."))
    events.insert(1, {"type": "response.vendor_note", "note": "x"})
    message = last(await collect(model(answering(sse(*events))))).message
    assert message == AssistantMessage(role="assistant", content=[TextBlock(type="text", text="Found it.")])


async def test_cache_counts_the_api_leaves_out_are_none_and_no_usage_is_none() -> None:
    usage = {"input_tokens": 20, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 10,
             "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 30}
    found = last(await collect(model(answering(turn(text_item("Hi"), usage=usage))))).usage
    assert found == Usage(input_tokens=20, output_tokens=10, cache_read_tokens=0, reasoning_tokens=0)
    assert last(await collect(model(answering(turn(text_item("Hi"), usage=None))))).usage is None


async def test_an_event_that_breaks_the_standard_fails_at_the_field() -> None:
    events = turn_events(text_item("Hi"))
    bad = next(e for e in events if e["type"] == "response.output_text.delta")
    bad["delta"] = 5
    with pytest.raises(OpenAIResponsesError, match=rf"^{BASE_URL}: event 3: delta: "):
        await collect(model(answering(sse(*events))))


# --- The request -----------------------------------------------------------------------------


async def test_the_request_is_the_settings_then_the_conversation_stateless() -> None:
    bodies: list[dict[str, Any]] = []
    responses_model = model(playing(bodies, turn(text_item("Hi"))), reasoning={"effort": "low"}, prompt_cache_key="k-1")
    await collect(responses_model, system_message="Answer briefly.", tools=[LOCKER, Tool(name="no_args", strict=True)])
    assert bodies[0] == {
        "model": "test-model",
        "reasoning": {"effort": "low"},
        "prompt_cache_key": "k-1",
        "instructions": "Answer briefly.",
        "input": [{"type": "message", "role": "user", "content": "What is Ada's locker code?"}],
        "tools": [
            {"type": "function", "name": "locker_code", "description": "Look up a locker.", "parameters": LOCKER.parameters, "strict": False},
            {"type": "function", "name": "no_args", "parameters": {"type": "object", "properties": {}}, "strict": True},
        ],
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "stream": True,
    }


async def test_no_system_message_sends_no_instructions_and_empty_values_are_sent() -> None:
    bodies: list[dict[str, Any]] = []
    responses_model = model(playing(bodies, turn(text_item("a")), turn(text_item("b"))))
    await collect(responses_model)
    await collect(responses_model, messages=[], system_message="")
    assert "instructions" not in bodies[0] and "tools" not in bodies[0]
    assert (bodies[1]["instructions"], bodies[1]["input"]) == ("", [])


async def test_the_conversation_becomes_input_items_in_order() -> None:
    bodies: list[dict[str, Any]] = []
    history = conversation(
        {"role": "user", "content": "Hello?"},
        {"role": "assistant", "content": [
            {"type": "reasoning", "text": "Thinking.", "origin": "other/anthropic-messages", "signature": "sig-1"},
            {"type": "text", "text": "Hello."},
        ]},
        {"role": "user", "content": "What is Ada's locker code?"},
        {"role": "assistant", "content": [
            {"type": "reasoning", "text": "Plain reasoning."},
            {"type": "reasoning", "text": "Someone else's.", "origin": "other/openai-responses", "id": "rs_0", "encrypted": "enc-0"},
            {"type": "reasoning", "text": "Need Ada's code.", "origin": ORIGIN, "id": "rs_1", "encrypted": "enc-1"},
            {"type": "reasoning", "text": "No id: can't go back.", "origin": ORIGIN, "encrypted": "enc-2"},
            {"type": "tool_call", "id": "call_1", "name": "locker_code", "arguments": '{"name":"Ada"}'},
            {"type": "tool_call", "id": "call_2", "name": "locker_code", "arguments": {"name": "Bob"}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "4711"},
        {"role": "tool", "tool_call_id": "call_2", "content": "No locker for 'Bob'.", "is_error": True},
        {"role": "assistant", "content": "4711"},
        {"role": "user", "content": "Thanks"},
    )
    await collect(model(playing(bodies, turn(text_item("You're welcome.")))), messages=history)
    assert bodies[0]["input"] == [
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
    responses_model = model(playing(
        bodies, turn(reasoning_item(["Need Ada's code."]), call_item("call_1", '{"name":"Ada"}')), turn(text_item("4711"))
    ))
    first = last(await collect(responses_model, tools=[LOCKER])).message
    assert first is not None
    following = [*HI, first, *conversation({"role": "tool", "tool_call_id": "call_1", "content": "4711"})]
    await collect(responses_model, messages=following, tools=[LOCKER])
    assert bodies[1]["input"][1:] == [
        {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Need Ada's code."}],
         "encrypted_content": "enc-1"},
        {"type": "function_call", "call_id": "call_1", "name": "locker_code", "arguments": '{"name":"Ada"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "4711"},
    ]


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({}, "settings need a model"),
        ({"model": "m", "store": True, "include": []}, "settings can't set store, include: the call gives them"),
    ],
)
def test_settings_need_a_model_and_cant_set_the_calls_fields(settings: dict[str, Any], message: str) -> None:
    with pytest.raises(OpenAIResponsesError, match=message):
        OpenAIResponsesModel(transport(answering(b"")), settings=settings, origin=ORIGIN)


async def test_the_factory_builds_the_transport_and_a_standard_model() -> None:
    responses_model = openai_responses_model(
        base_url=HttpUrl(BASE_URL), api_key=SecretStr("factory-key"), settings={"model": "gpt-6-luna"}, timeout=5, max_retries=0
    )
    try:
        client = responses_model._transport._client
        assert client.api_key == "factory-key"
        assert str(client.base_url).rstrip("/") == BASE_URL
        assert (client.timeout, client.max_retries) == (5, 0)
        assert responses_model._settings == {"model": "gpt-6-luna"}
        assert responses_model._origin == f"{BASE_URL}/openai-responses"
    finally:
        await responses_model.aclose()

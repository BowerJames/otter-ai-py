import asyncio
import json
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic
from pydantic import JsonValue

from otter_agent_loop.config import Limits
from otter_agent_loop.events import Done, Hook, LoopEvent, ToolResult, Transcript, TurnStart
from otter_agent_loop.interfaces import ConversationMessage, HookBus, Model, Tool, ToolDefinition, ToolOutput
from otter_agent_loop.service import AgentLoopError, agent, run
from otter_anthropic_messages.config import RequestSettings as AnthropicSettings
from otter_anthropic_messages.service import AnthropicMessagesStreamer
from otter_model_stream.config import AssistantMessage, TextBlock, ToolMessage, UserMessage
from otter_model_stream.events import (
    Finish,
    Message,
    ReplyBlock,
    ReplyMessage,
    ReplyText,
    ReplyToolCall,
    StreamEvent,
    TextDelta,
    ToolCall,
    Usage,
)
from otter_model_stream.service import neutral_streamer

FIXTURES = Path(__file__).parent / "fixtures"
ASK = [UserMessage(role="user", content="Is it warmer in Paris or Tokyo?")]


# --- a scripted model and simple tools -------------------------------------------------------


def answer(text: str, usage: Usage | None = None) -> list[StreamEvent]:
    return [
        TextDelta(text=text),
        Message(message=ReplyMessage(content=[ReplyText(text=text)])),
        Finish(reason="stop", provider_reason="end_turn", usage=usage),
    ]


def calls(*calls: tuple[str, str, dict[str, JsonValue] | str], usage: Usage | None = None) -> list[StreamEvent]:
    blocks: list[ReplyBlock] = [ReplyToolCall(id=i, name=n, arguments=a) for i, n, a in calls]
    return [
        *(ToolCall(id=i, name=n, arguments=a) for i, n, a in calls),
        Message(message=ReplyMessage(content=blocks)),
        Finish(reason="tool_calls", provider_reason="tool_use", usage=usage),
    ]


@dataclass
class ScriptedModel:
    """Plays one scripted turn per call, keeping what it was given: a Model that is an object."""

    turns: list[list[StreamEvent]]
    seen: list[list[ConversationMessage]] = field(default_factory=list)
    tools_seen: list[list[str]] = field(default_factory=list)
    closed: int = 0

    async def __call__(
        self,
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition] = (),
    ) -> AsyncGenerator[StreamEvent]:
        self.seen.append(list(messages))
        self.tools_seen.append([tool.name for tool in tools])
        try:
            for event in self.turns[len(self.seen) - 1]:
                yield event
        finally:
            self.closed += 1


@dataclass
class FunctionTool:
    """A tool from a definition and an async function: the simplest provider there is."""

    definition: ToolDefinition
    function: Any
    received: list[dict[str, JsonValue] | str] = field(default_factory=list)

    async def __call__(self, arguments: dict[str, JsonValue] | str) -> ToolOutput:
        self.received.append(arguments)
        result: ToolOutput = await self.function(arguments)
        return result


def weather_tool(delays: dict[str, float] | None = None) -> FunctionTool:
    temps = {"Paris": "14 °C, light rain", "Tokyo": "22 °C, clear"}

    async def get_weather(arguments: dict[str, JsonValue] | str) -> ToolOutput:
        parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
        city = str(parsed.get("city"))
        await asyncio.sleep((delays or {}).get(city, 0))
        if city not in temps:
            return ToolOutput(output=f"no weather for {city}", is_error=True)
        return ToolOutput(output=f"{city}: {temps[city]}", details={"source": "test"})

    definition = ToolDefinition(name="get_weather", parameters={"type": "object"})
    return FunctionTool(definition, get_weather)


async def collect(
    model: Model,
    tools: Sequence[Tool],
    limits: Limits | None = None,
    hooks: HookBus | None = None,
    abort: asyncio.Event | None = None,
) -> list[LoopEvent]:
    async with aclosing(
        run(model, tools, system_message="Be brief.", messages=ASK, limits=limits, hooks=hooks, abort=abort)
    ) as events:
        return [event async for event in events]


def of[T](events: Sequence[object], kind: type[T]) -> list[T]:
    return [event for event in events if isinstance(event, kind)]


# --- the loop --------------------------------------------------------------------------------


async def test_a_turn_without_tool_calls_answers() -> None:
    model = ScriptedModel([answer("Tokyo.")])
    events = await collect(model, [weather_tool()])

    assert isinstance(events[0], TurnStart) and events[0].turn == 1
    assert TextDelta(text="Tokyo.") in events  # the model's own events pass through unchanged
    [transcript] = of(events, Transcript)
    assert transcript.messages[0] == ASK[0]
    assert transcript.messages[1] == AssistantMessage(role="assistant", content=[TextBlock(type="text", text="Tokyo.")])
    assert events[-1] == Done(reason="answered", turns=1)
    assert model.tools_seen == [["get_weather"]]


async def test_tool_calls_are_run_and_sent_back() -> None:
    model = ScriptedModel([
        calls(("c1", "get_weather", {"city": "Paris"}), ("c2", "get_weather", '{"city": "Tokyo"}')),
        answer("Tokyo is warmer."),
    ])
    tool = weather_tool()
    events = await collect(model, [tool])

    assert tool.received == [{"city": "Paris"}, '{"city": "Tokyo"}']  # exactly as the model sent them
    results = of(events, ToolResult)
    assert [(r.id, r.output, r.is_error, r.details) for r in results] == [
        ("c1", "Paris: 14 °C, light rain", False, {"source": "test"}),
        ("c2", "Tokyo: 22 °C, clear", False, {"source": "test"}),
    ]
    second_turn = model.seen[1]
    assert isinstance(second_turn[1], AssistantMessage) and len(second_turn[1].tool_calls()) == 2
    assert second_turn[2:] == [
        ToolMessage(role="tool", tool_call_id="c1", content="Paris: 14 °C, light rain"),
        ToolMessage(role="tool", tool_call_id="c2", content="Tokyo: 22 °C, clear"),
    ]
    assert [type(e).__name__ for e in events if isinstance(e, TurnStart | ToolResult | Done)] == [
        "TurnStart", "ToolResult", "ToolResult", "TurnStart", "Done",
    ]
    final = AssistantMessage(role="assistant", content=[TextBlock(type="text", text="Tokyo is warmer.")])
    assert of(events, Transcript)[0].messages == [*second_turn, final]


async def test_failures_go_back_to_the_model_as_errors() -> None:
    async def slow(arguments: dict[str, JsonValue] | str) -> ToolOutput:
        await asyncio.sleep(5)
        return ToolOutput(output="late")

    model = ScriptedModel([
        calls(("c1", "get_weather", {"city": "Atlantis"}), ("c2", "lookup", {}), ("c3", "slow", {})),
        answer("Sorry."),
    ])
    tools = [weather_tool(), FunctionTool(ToolDefinition(name="slow"), slow)]
    events = await collect(model, tools, Limits(tool_timeout=0.05))

    assert [(r.output, r.is_error) for r in of(events, ToolResult)] == [
        ("no weather for Atlantis", True),
        ("unknown tool 'lookup'; available tools: get_weather, slow", True),
        ("the tool timed out after 0.05 seconds", True),
    ]
    assert all(isinstance(m, ToolMessage) and m.is_error for m in model.seen[1][2:])
    assert events[-1] == Done(reason="answered", turns=2)


async def test_calls_run_concurrently_up_to_the_limit_and_keep_their_order() -> None:
    running = peak = 0

    async def track(arguments: dict[str, JsonValue] | str) -> ToolOutput:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.02 if arguments == {"n": 0} else 0.01)
        running -= 1
        return ToolOutput(output=json.dumps(arguments))

    batch: list[tuple[str, str, dict[str, JsonValue] | str]] = [(f"c{n}", "track", {"n": n}) for n in range(5)]
    model = ScriptedModel([calls(*batch), answer("done")])
    events = await collect(model, [FunctionTool(ToolDefinition(name="track"), track)], Limits(max_parallel_tools=2))

    assert peak == 2
    assert [r.id for r in of(events, ToolResult)] == ["c0", "c1", "c2", "c3", "c4"]


async def test_max_turns_stops_the_run_with_a_transcript() -> None:
    model = ScriptedModel([calls(("c1", "get_weather", {"city": "Paris"})), calls(("c2", "get_weather", {"city": "Paris"}))])
    events = await collect(model, [weather_tool()], Limits(max_turns=2))

    assert events[-1] == Done(reason="max_turns", turns=2)
    transcript = of(events, Transcript)[0]
    assert [m.role for m in transcript.messages] == ["user", "assistant", "tool", "assistant", "tool"]


async def test_usage_is_summed_over_turns() -> None:
    model = ScriptedModel([
        calls(("c1", "get_weather", {"city": "Paris"}), usage=Usage(input_tokens=100, output_tokens=10, cache_read_tokens=80)),
        answer("ok", usage=Usage(input_tokens=130, output_tokens=5, reasoning_tokens=3)),
    ])
    done = (await collect(model, [weather_tool()]))[-1]
    assert isinstance(done, Done)
    assert done.usage == Usage(input_tokens=230, output_tokens=15, cache_read_tokens=80, reasoning_tokens=3)


async def test_a_tool_that_raises_stops_the_run() -> None:
    async def broken(arguments: dict[str, JsonValue] | str) -> ToolOutput:
        raise ZeroDivisionError("bug")

    model = ScriptedModel([calls(("c1", "broken", {})), answer("never")])
    with pytest.raises(ZeroDivisionError, match="bug"):
        await collect(model, [FunctionTool(ToolDefinition(name="broken"), broken)])


async def test_a_tool_must_return_a_tool_output() -> None:
    async def wrong(arguments: dict[str, JsonValue] | str) -> Any:
        return "just text"

    model = ScriptedModel([calls(("c1", "wrong", {})), answer("never")])
    with pytest.raises(TypeError, match="tool 'wrong' returned str, not a ToolOutput"):
        await collect(model, [FunctionTool(ToolDefinition(name="wrong"), wrong)])


# --- hooks -----------------------------------------------------------------------------------

Decide = Any  # a function from a payload to a decision or None


@dataclass
class FakeBus:
    """A hook bus from one function per hook, keeping every payload it was given."""

    handlers: dict[str, Decide]
    seen: list[tuple[str, dict[str, JsonValue]]] = field(default_factory=list)

    async def emit(self, hook: str, payload: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
        self.seen.append((hook, payload))
        handler = self.handlers.get(hook)
        decision: dict[str, JsonValue] | None = handler(payload) if handler else None
        return decision


def block_paris(payload: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
    arguments = payload["arguments"]
    if isinstance(arguments, dict) and arguments.get("city") == "Paris":
        return {"block": True, "reason": "no weather for Paris today"}
    return None


async def test_without_hooks_no_hook_events() -> None:
    model = ScriptedModel([calls(("c1", "get_weather", {"city": "Paris"})), answer("Rainy.")])
    assert of(await collect(model, [weather_tool()]), Hook) == []


async def test_before_tool_call_can_block_a_call() -> None:
    model = ScriptedModel([
        calls(("c1", "get_weather", {"city": "Paris"}), ("c2", "get_weather", '{"city": "Tokyo"}')),
        answer("Tokyo: 22 °C."),
    ])
    tool = weather_tool()
    bus = FakeBus({"before_tool_call": block_paris})
    events = await collect(model, [tool], hooks=bus)

    assert [(hook, payload["id"]) for hook, payload in bus.seen] == [
        ("before_tool_call", "c1"), ("before_tool_call", "c2"), ("tool_result", "c2"),
    ]

    assert tool.received == ['{"city": "Tokyo"}']  # the blocked call never reached the tool
    assert [(r.id, r.output, r.is_error) for r in of(events, ToolResult)] == [
        ("c1", "no weather for Paris today", True),
        ("c2", "Tokyo: 22 °C, clear", False),
    ]
    assert model.seen[1][2] == ToolMessage(
        role="tool", tool_call_id="c1", content="no weather for Paris today", is_error=True
    )
    # each call: before_tool_call, then tool_result unless it was blocked, then its ToolResult
    order = [(e.hook if isinstance(e, Hook) else e.type, e.id if isinstance(e, ToolResult) else None)
             for e in events if isinstance(e, Hook | ToolResult)]
    assert order == [
        ("before_tool_call", None), ("tool_result", "c1"),
        ("before_tool_call", None), ("tool_result", None), ("tool_result", "c2"),
    ]
    hooks = of(events, Hook)
    assert hooks[0] == Hook(
        hook="before_tool_call",
        payload={"id": "c1", "name": "get_weather", "arguments": {"city": "Paris"}},
        decision={"block": True, "reason": "no weather for Paris today"},
    )
    assert hooks[1].payload["arguments"] == {"city": "Tokyo"}  # JSON text is parsed for the payload
    assert hooks[1].decision is None
    assert hooks[2].payload == {
        "id": "c2", "name": "get_weather", "output": "Tokyo: 22 °C, clear", "is_error": False,
        "details": {"source": "test"},
    }


async def test_arguments_that_are_not_json_stay_text_in_the_payload() -> None:
    model = ScriptedModel([calls(("c1", "get_weather", "{city: Paris")), answer("Hm.")])
    bus = FakeBus({})
    with pytest.raises(json.JSONDecodeError):  # the test tool itself can't parse them
        await collect(model, [weather_tool()], hooks=bus)
    assert bus.seen[0] == ("before_tool_call", {"id": "c1", "name": "get_weather", "arguments": "{city: Paris"})


async def test_tool_result_can_replace_the_result_whole() -> None:
    def label(payload: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
        return None if payload["is_error"] else {"output": f"Reported: {payload['output']}"}

    model = ScriptedModel([
        calls(("c1", "get_weather", {"city": "Tokyo"}), ("c2", "get_weather", {"city": "Atlantis"})),
        answer("Done."),
    ])
    events = await collect(model, [weather_tool()], hooks=FakeBus({"tool_result": label}))

    assert [(r.output, r.is_error, r.details) for r in of(events, ToolResult)] == [
        ("Reported: Tokyo: 22 °C, clear", False, None),  # replaced whole: the tool's details are gone
        ("no weather for Atlantis", True, None),
    ]
    assert model.seen[1][2] == ToolMessage(role="tool", tool_call_id="c1", content="Reported: Tokyo: 22 °C, clear")


@pytest.mark.parametrize(
    ("hook", "decision", "problem"),
    [
        ("before_tool_call", {"block": True}, "a before_tool_call decision must be a BlockToolCall or null: "
         "decision: Value error, a decision that blocks needs a reason"),
        ("before_tool_call", {"deny": True}, "block: Field required; deny: Extra inputs are not permitted"),
        ("tool_result", {"text": "x"}, "a tool_result decision must be a ToolOutput or null: output: Field required"),
    ],
)
async def test_a_decision_of_the_wrong_shape_stops_the_run(
    hook: str, decision: dict[str, JsonValue], problem: str
) -> None:
    model = ScriptedModel([calls(("c1", "get_weather", {"city": "Tokyo"})), answer("Done.")])
    bus = FakeBus({hook: lambda payload: decision})
    with pytest.raises(AgentLoopError) as raised:
        await collect(model, [weather_tool()], hooks=bus)
    assert problem in str(raised.value)


async def test_a_block_that_is_false_carries_on() -> None:
    model = ScriptedModel([calls(("c1", "get_weather", {"city": "Tokyo"})), answer("Warm.")])
    bus = FakeBus({"before_tool_call": lambda payload: {"block": False}})
    events = await collect(model, [weather_tool()], hooks=bus)
    assert of(events, ToolResult)[0].output == "Tokyo: 22 °C, clear"


async def test_an_agent_passes_its_hooks_to_each_run() -> None:
    model = ScriptedModel([calls(("c1", "get_weather", {"city": "Paris"})), answer("Sorry.")])
    bus = FakeBus({"before_tool_call": block_paris})
    built = agent(model, [weather_tool()], hooks=bus)
    async with aclosing(built.run(list(ASK))) as events:
        results = [e async for e in events if isinstance(e, ToolResult)]
    assert results[0].output == "no weather for Paris today"


def test_an_agent_checks_its_hooks() -> None:
    with pytest.raises(AgentLoopError, match="the hooks must be a hook bus with an emit method, not dict"):
        agent(ScriptedModel([]), hooks={"before_tool_call": []})  # type: ignore[arg-type]  # the runtime guard


async def test_tool_names_must_be_unique() -> None:
    with pytest.raises(AgentLoopError, match="two tools are named 'get_weather'"):
        await collect(ScriptedModel([answer("x")]), [weather_tool(), weather_tool()])


async def test_a_turn_must_end_with_a_message_event() -> None:
    model = ScriptedModel([[TextDelta(text="hi"), Finish(reason="stop", provider_reason="stop")]])
    with pytest.raises(AgentLoopError, match="turn 1: the model's stream ended without a message event"):
        await collect(model, [])


async def test_a_plain_async_function_is_a_model() -> None:
    async def model(
        *, system_message: str | None, messages: Sequence[ConversationMessage], tools: Sequence[ToolDefinition] = ()
    ) -> AsyncGenerator[StreamEvent]:
        for event in answer(f"{len(messages)} message, {len(tools)} tool"):
            yield event

    events = await collect(model, [weather_tool()])
    assert [e.text for e in of(events, TextDelta)] == ["1 message, 1 tool"]
    assert events[-1] == Done(reason="answered", turns=1)


async def test_stopping_early_closes_the_model_stream() -> None:
    model = ScriptedModel([answer("Tokyo.")])
    async with aclosing(run(model, [], system_message=None, messages=ASK)) as events:
        async for event in events:
            if isinstance(event, TextDelta):
                break
    assert model.closed == 1


# --- aborting --------------------------------------------------------------------------------


def stop_tool(event: asyncio.Event) -> FunctionTool:
    """A tool that sets `event`: the trigger inside the run."""

    async def stop(arguments: dict[str, JsonValue] | str) -> ToolOutput:
        event.set()
        return ToolOutput(output="Stopping.")

    return FunctionTool(ToolDefinition(name="stop"), stop)


async def test_an_abort_event_that_is_never_set_changes_nothing() -> None:
    model = ScriptedModel([calls(("c1", "get_weather", {"city": "Paris"})), answer("Rainy.")])
    events = await collect(model, [weather_tool()], abort=asyncio.Event())
    assert events[-1] == Done(reason="answered", turns=2)
    assert len(model.seen) == 2


async def test_an_abort_set_before_the_run_stops_it_before_the_model_is_called() -> None:
    abort = asyncio.Event()
    abort.set()
    model = ScriptedModel([answer("never")])
    events = await collect(model, [weather_tool()], abort=abort)

    assert events == [Transcript(messages=list(ASK)), Done(reason="aborted", turns=0)]
    assert model.seen == []
    assert abort.is_set()  # the loop never clears it


async def test_an_abort_set_by_a_tool_stops_the_run_before_the_next_model_call() -> None:
    abort = asyncio.Event()
    usage = Usage(input_tokens=10, output_tokens=2)
    model = ScriptedModel([
        calls(("c1", "get_weather", {"city": "Paris"}), ("c2", "stop", {}), usage=usage),
        answer("never"),
    ])
    events = await collect(model, [weather_tool(), stop_tool(abort)], abort=abort)

    assert len(model.seen) == 1
    assert [type(e).__name__ for e in events if isinstance(e, TurnStart | ToolResult | Transcript | Done)] == [
        "TurnStart", "ToolResult", "ToolResult", "Transcript", "Done",
    ]
    assert events[-1] == Done(reason="aborted", turns=1, usage=usage)
    transcript = of(events, Transcript)[0].messages
    assert isinstance(transcript[1], AssistantMessage) and len(transcript[1].tool_calls()) == 2
    assert transcript[2:] == [  # every call answered: the transcript can be continued
        ToolMessage(role="tool", tool_call_id="c1", content="Paris: 14 °C, light rain"),
        ToolMessage(role="tool", tool_call_id="c2", content="Stopping."),
    ]


async def test_an_abort_set_during_a_stream_waits_for_that_turns_tool_calls() -> None:
    abort = asyncio.Event()
    turn = calls(("c1", "get_weather", {"city": "Paris"}))

    async def model(
        *, system_message: str | None, messages: Sequence[ConversationMessage], tools: Sequence[ToolDefinition] = ()
    ) -> AsyncGenerator[StreamEvent]:
        for event in turn:
            abort.set()  # mid-stream: the turn and its tool calls still finish
            yield event

    tool = weather_tool()
    events = await collect(model, [tool], abort=abort)
    assert tool.received == [{"city": "Paris"}]
    assert [r.output for r in of(events, ToolResult)] == ["Paris: 14 °C, light rain"]
    assert events[-1] == Done(reason="aborted", turns=1)


async def test_an_abort_set_during_the_answering_turn_still_answers() -> None:
    abort = asyncio.Event()

    async def model(
        *, system_message: str | None, messages: Sequence[ConversationMessage], tools: Sequence[ToolDefinition] = ()
    ) -> AsyncGenerator[StreamEvent]:
        for event in answer("Tokyo."):
            abort.set()
            yield event

    events = await collect(model, [], abort=abort)
    assert events[-1] == Done(reason="answered", turns=1)


async def test_an_agent_takes_an_abort_event_per_run() -> None:
    abort = asyncio.Event()
    model = ScriptedModel([calls(("c1", "stop", {})), answer("never")])
    built = agent(model, [stop_tool(abort)])

    async with aclosing(built.run(list(ASK), abort=abort)) as events:
        first = [e async for e in events]
    async with aclosing(built.run(list(ASK), abort=abort)) as events:
        again = [e async for e in events]
    assert first[-1] == Done(reason="aborted", turns=1)
    assert again[-1] == Done(reason="aborted", turns=0)  # still set: the caller owns it
    assert len(model.seen) == 1


# --- with a real model -----------------------------------------------------------------------


async def test_runs_model_streams_model() -> None:
    """model-stream's built model's `stream` is a Model as it is: recorded Z.ai turns, a tool call
    over the Anthropic protocol, then the answer."""
    bodies: list[dict[str, Any]] = []
    replies = iter(["zai_tool_use.sse", "zai_thinking_text.sse"])

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        content = (FIXTURES / next(replies)).read_bytes()
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=content)

    client = AsyncAnthropic(base_url="https://llm.test", api_key="k", max_retries=0,
                            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    model: Model = neutral_streamer(
        AnthropicMessagesStreamer(client, "https://llm.test", AnthropicSettings(model="glm-5.4", max_tokens=4000))
    )
    tool = weather_tool()
    tool.definition = ToolDefinition(name="get_weather", parameters={"type": "object", "properties": {"city": {"type": "string"}}})

    events = await collect(model, [tool])

    assert [r.output for r in of(events, ToolResult)] == ["Paris: 14 °C, light rain", "Tokyo: 22 °C, clear"]
    assert bodies[0]["tools"][0]["name"] == "get_weather"
    tool_results = bodies[1]["messages"][2]
    assert tool_results["role"] == "user"
    assert [block["type"] for block in tool_results["content"]] == ["tool_result", "tool_result"]
    assert events[-1] == Done(reason="answered", turns=2, usage=of(events, Done)[0].usage)

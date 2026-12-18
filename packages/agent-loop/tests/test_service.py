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
from otter_agent_loop.events import Done, Hook, LoopEvent, ToolMessageEvent, ToolStart, TurnStart
from otter_agent_loop.interfaces import (
    ConversationMessage,
    HookBus,
    Model,
    ToolDefinition,
    ToolExecutor,
    ToolOutput,
)
from otter_agent_loop.service import AgentLoopError, run
from otter_anthropic_messages.config import RequestSettings as AnthropicSettings
from otter_anthropic_messages.service import AnthropicMessagesStreamer
from otter_model_stream.conversation import AssistantBlock, AssistantMessage, TextBlock, ToolCallBlock, ToolMessage, UserMessage
from otter_model_stream.events import (
    AssistantMessageEvent,
    StreamEvent,
    TextDelta,
    Usage,
)
from otter_model_stream.service import neutral_streamer

FIXTURES = Path(__file__).parent / "fixtures"
ASK = [UserMessage(role="user", content="Is it warmer in Paris or Tokyo?")]


# --- a scripted model and simple tools -------------------------------------------------------


def answer(text: str, usage: Usage | None = None) -> list[StreamEvent]:
    return [
        TextDelta(text=text),
        AssistantMessageEvent(
            message=AssistantMessage(role="assistant", content=[TextBlock(type="text", text=text)]), reason="stop", provider_reason="end_turn", usage=usage
        ),
    ]


def calls(*calls: tuple[str, str, dict[str, JsonValue] | str], usage: Usage | None = None) -> list[StreamEvent]:
    blocks: list[AssistantBlock] = [ToolCallBlock(type="tool_call", id=i, name=n, arguments=a) for i, n, a in calls]
    return [
        AssistantMessageEvent(
            message=AssistantMessage(role="assistant", content=blocks), reason="tool_calls", provider_reason="tool_use", usage=usage
        ),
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
    """A test tool from a definition and an async function. The loop knows nothing of tools:
    ByName couples a list of these into the executor it is given."""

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


class ByName:
    """A test executor: runs each call on the FunctionTool of that name."""

    def __init__(self, tools: Sequence[FunctionTool]) -> None:
        self.tools = {tool.definition.name: tool for tool in tools}

    async def __call__(self, call: ToolCallBlock, /) -> ToolOutput:
        tool = self.tools.get(call.name)
        if tool is None:
            return ToolOutput(output=f"no {call.name} here", is_error=True)
        return await tool(call.arguments)


@dataclass
class RecordingExecutor:
    """A test executor: records every call it gets, and answers each with `answer`."""

    answer: ToolOutput = field(default_factory=lambda: ToolOutput(output="handled"))
    calls: list[ToolCallBlock] = field(default_factory=list)

    async def __call__(self, call: ToolCallBlock, /) -> ToolOutput:
        self.calls.append(call)
        return self.answer


async def collect(
    model: Model,
    tools: Sequence[FunctionTool],
    limits: Limits | None = None,
    hooks: HookBus | None = None,
    abort: asyncio.Event | None = None,
    *,
    executor: ToolExecutor | None = None,
    definitions: Sequence[ToolDefinition] | None = None,
) -> list[LoopEvent]:
    async with aclosing(
        run(
            model,
            tool_definitions=[tool.definition for tool in tools] if definitions is None else definitions,
            tool_executor=ByName(tools) if executor is None else executor,
            system_message="Be brief.",
            messages=ASK,
            limits=limits,
            hooks=hooks,
            abort=abort,
        )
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
    assert of(events, AssistantMessageEvent) == answer("Tokyo.")[1:]
    assert model.seen == [list(ASK)]
    assert (events[-1], len(of(events, TurnStart))) == (Done(reason="answered"), 1)
    assert model.tools_seen == [["get_weather"]]


async def test_tool_calls_are_run_and_sent_back() -> None:
    model = ScriptedModel([
        calls(("c1", "get_weather", {"city": "Paris"}), ("c2", "get_weather", '{"city": "Tokyo"}')),
        answer("Tokyo is warmer."),
    ])
    tool = weather_tool()
    events = await collect(model, [tool])

    assert tool.received == [{"city": "Paris"}, '{"city": "Tokyo"}']  # exactly as the model sent them
    results = of(events, ToolMessageEvent)
    assert [(r.message.tool_call_id, r.message.content, r.message.is_error, r.details) for r in results] == [
        ("c1", "Paris: 14 °C, light rain", None, {"source": "test"}),
        ("c2", "Tokyo: 22 °C, clear", None, {"source": "test"}),
    ]
    second_turn = model.seen[1]
    assert isinstance(second_turn[1], AssistantMessage) and len(second_turn[1].tool_calls()) == 2
    assert second_turn[2:] == [
        ToolMessage(role="tool", tool_call_id="c1", content="Paris: 14 °C, light rain"),
        ToolMessage(role="tool", tool_call_id="c2", content="Tokyo: 22 °C, clear"),
    ]
    assert [type(e).__name__ for e in events if isinstance(e, TurnStart | ToolMessageEvent | Done)] == [
        "TurnStart", "ToolMessageEvent", "ToolMessageEvent", "TurnStart", "Done",
    ]
    assert (events[-1], len(of(events, TurnStart))) == (Done(reason="answered"), 2)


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

    assert {r.message.tool_call_id: (r.message.content, r.message.is_error) for r in of(events, ToolMessageEvent)} == {
        "c1": ("no weather for Atlantis", True),
        "c2": ("no lookup here", True),
        "c3": ("the tool timed out after 0.05 seconds", True),
    }
    assert of(events, ToolMessageEvent)[-1].message.tool_call_id == "c3"  # the timeout finishes last
    assert all(isinstance(m, ToolMessage) and m.is_error for m in model.seen[1][2:])
    assert (events[-1], len(of(events, TurnStart))) == (Done(reason="answered"), 2)


async def test_every_call_goes_to_the_executor_whole() -> None:
    model = ScriptedModel([
        calls(("c1", "files.read", {"path": "x"}), ("c2", "get_weather", '{"city": "Paris"')),
        answer("Sorry."),
    ])
    executor = RecordingExecutor(ToolOutput(output="not here", is_error=True))
    events = await collect(model, [weather_tool()], executor=executor)

    # A name never offered and JSON text that doesn't parse both reach the executor as sent.
    assert sorted((c.id, c.name, c.arguments) for c in executor.calls) == [
        ("c1", "files.read", {"path": "x"}),
        ("c2", "get_weather", '{"city": "Paris"'),
    ]
    assert {(r.message.tool_call_id, r.message.content, r.message.is_error) for r in of(events, ToolMessageEvent)} == {
        ("c1", "not here", True),
        ("c2", "not here", True),
    }
    assert (events[-1], len(of(events, TurnStart))) == (Done(reason="answered"), 2)  # the model got to correct itself


async def test_the_model_is_offered_the_definitions_as_given() -> None:
    model = ScriptedModel([calls(("c1", "lookup", {})), answer("ok")])
    definitions = [ToolDefinition(name="get_weather"), ToolDefinition(name="get_weather"), ToolDefinition(name="b")]
    events = await collect(model, [], executor=RecordingExecutor(), definitions=definitions)

    # No checks: duplicates pass through, and the executor needn't know what was offered.
    assert model.tools_seen == [["get_weather", "get_weather", "b"]] * 2
    assert of(events, ToolMessageEvent)[0].message.content == "handled"


async def test_a_turn_with_no_content_answers_and_adds_nothing() -> None:
    model = ScriptedModel([[AssistantMessageEvent(message=None, reason="stop", provider_reason="end_turn")]])
    events = await collect(model, [])

    assert events[-1] == Done(reason="answered")
    assert model.seen == [list(ASK)]


async def test_calls_run_concurrently_up_to_the_limit_and_report_as_they_finish() -> None:
    running = peak = 0

    async def track(arguments: dict[str, JsonValue] | str) -> ToolOutput:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.1 if arguments == {"n": 0} else 0.01)
        running -= 1
        return ToolOutput(output=json.dumps(arguments))

    batch: list[tuple[str, str, dict[str, JsonValue] | str]] = [(f"c{n}", "track", {"n": n}) for n in range(5)]
    model = ScriptedModel([calls(*batch), answer("done")])
    events = await collect(model, [FunctionTool(ToolDefinition(name="track"), track)], Limits(max_parallel_tools=2))

    assert peak == 2
    # c0 is slow: c1 to c4 share the other slot, one after another, and each is reported as it ends
    finished = ["c1", "c2", "c3", "c4", "c0"]
    assert [r.message.tool_call_id for r in of(events, ToolMessageEvent)] == finished
    assert [s.tool_call_id for s in of(events, ToolStart)] == ["c0", "c1", "c2", "c3", "c4"]
    assert [m.tool_call_id for m in model.seen[1][2:] if isinstance(m, ToolMessage)] == finished  # the conversation's order
    for n in range(5):  # each call starts before it ends
        kinds = [type(e).__name__ for e in events if isinstance(e, ToolStart | ToolMessageEvent)
                 and (e.tool_call_id if isinstance(e, ToolStart) else e.message.tool_call_id) == f"c{n}"]
        assert kinds == ["ToolStart", "ToolMessageEvent"]


async def test_max_turns_stops_the_run() -> None:
    model = ScriptedModel([calls(("c1", "get_weather", {"city": "Paris"})), calls(("c2", "get_weather", {"city": "Paris"}))])
    events = await collect(model, [weather_tool()], Limits(max_turns=2))

    assert (events[-1], len(of(events, TurnStart))) == (Done(reason="max_turns"), 2)
    assert len(model.seen) == 2
    assert [m.role for m in model.seen[1]] == ["user", "assistant", "tool"]
    assert [r.message.tool_call_id for r in of(events, ToolMessageEvent)] == ["c1", "c2"]  # turn 2's call still ran


async def test_each_turns_usage_comes_on_its_assistant_message() -> None:
    first = Usage(input_tokens=100, output_tokens=10, cache_read_tokens=80)
    second = Usage(input_tokens=130, output_tokens=5, reasoning_tokens=3)
    model = ScriptedModel([calls(("c1", "get_weather", {"city": "Paris"}), usage=first), answer("ok", usage=second)])
    events = await collect(model, [weather_tool()])

    assert [event.usage for event in of(events, AssistantMessageEvent)] == [first, second]
    assert events[-1] == Done(reason="answered")


async def test_a_tool_that_raises_stops_the_run() -> None:
    async def broken(arguments: dict[str, JsonValue] | str) -> ToolOutput:
        raise ZeroDivisionError("bug")

    model = ScriptedModel([calls(("c1", "broken", {})), answer("never")])
    with pytest.raises(ZeroDivisionError, match="bug"):
        await collect(model, [FunctionTool(ToolDefinition(name="broken"), broken)])


async def test_a_tool_that_raises_cancels_the_turns_other_calls() -> None:
    cancelled = asyncio.Event()

    async def broken(arguments: dict[str, JsonValue] | str) -> ToolOutput:
        await asyncio.sleep(0.01)
        raise ZeroDivisionError("bug")

    async def slow(arguments: dict[str, JsonValue] | str) -> ToolOutput:
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return ToolOutput(output="late")

    tools = [FunctionTool(ToolDefinition(name="broken"), broken), FunctionTool(ToolDefinition(name="slow"), slow)]
    model = ScriptedModel([calls(("c1", "slow", {}), ("c2", "broken", {})), answer("never")])
    with pytest.raises(ZeroDivisionError, match="bug"):
        await collect(model, tools)
    assert cancelled.is_set()


async def test_each_calls_events_arrive_while_it_is_still_running() -> None:
    gate = asyncio.Event()

    async def waits(arguments: dict[str, JsonValue] | str) -> ToolOutput:
        await gate.wait()
        return ToolOutput(output="done")

    def allow(payload: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
        return None

    model = ScriptedModel([calls(("c1", "waits", {})), answer("ok")])
    seen: list[str] = []
    async with aclosing(
        run(model, tool_definitions=[ToolDefinition(name="waits")],
            tool_executor=ByName([FunctionTool(ToolDefinition(name="waits"), waits)]),
            system_message=None, messages=ASK, hooks=FakeBus({"before_tool_call": allow, "tool_result": allow}))
    ) as events:
        async for event in events:
            seen.append(event.type if not isinstance(event, Hook) else event.hook)
            if isinstance(event, ToolStart):
                # the tool is still waiting: its decision and its start have been reported already
                assert seen[-2:] == ["before_tool_call", "tool_start"] and not gate.is_set()
                gate.set()
    assert seen[seen.index("assistant_message") + 1:seen.index("tool_message") + 1] == [
        "before_tool_call", "tool_start", "tool_result", "tool_message",
    ]


async def test_a_blocked_call_never_starts() -> None:
    def block(payload: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
        return {"block": True, "reason": "not today"}

    model = ScriptedModel([calls(("c1", "get_weather", {"city": "Paris"})), answer("Sorry.")])
    events = await collect(model, [weather_tool()], hooks=FakeBus({"before_tool_call": block}))

    assert of(events, ToolStart) == []
    [result] = of(events, ToolMessageEvent)
    assert (result.message.content, result.duration) == ("not today", 0)


async def test_the_executor_must_return_a_tool_output() -> None:
    async def wrong(arguments: dict[str, JsonValue] | str) -> Any:
        return "just text"

    model = ScriptedModel([calls(("c1", "wrong", {})), answer("never")])
    with pytest.raises(TypeError, match="the tool executor returned str for 'wrong', not a ToolOutput"):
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
    assert [(r.message.tool_call_id, r.message.content, r.message.is_error) for r in of(events, ToolMessageEvent)] == [
        ("c1", "no weather for Paris today", True),
        ("c2", "Tokyo: 22 °C, clear", None),
    ]
    assert model.seen[1][2] == ToolMessage(
        role="tool", tool_call_id="c1", content="no weather for Paris today", is_error=True
    )
    # each call: before_tool_call, then tool_result unless it was blocked, then its tool_message
    order = [
        (e.hook, None) if isinstance(e, Hook) else (e.type, e.message.tool_call_id)
        for e in events if isinstance(e, Hook | ToolMessageEvent)
    ]
    assert order == [
        ("before_tool_call", None), ("tool_message", "c1"),
        ("before_tool_call", None), ("tool_result", None), ("tool_message", "c2"),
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

    assert [(r.message.content, r.message.is_error, r.details) for r in of(events, ToolMessageEvent)] == [
        ("Reported: Tokyo: 22 °C, clear", None, None),  # replaced whole: the tool's details are gone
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
    assert of(events, ToolMessageEvent)[0].message.content == "Tokyo: 22 °C, clear"


async def test_a_turn_must_end_with_a_message_event() -> None:
    model = ScriptedModel([[TextDelta(text="hi")]])
    with pytest.raises(AgentLoopError, match="turn 1: the model's stream ended without an assistant_message event"):
        await collect(model, [])


async def test_a_plain_async_function_is_a_model() -> None:
    async def model(
        *, system_message: str | None, messages: Sequence[ConversationMessage], tools: Sequence[ToolDefinition] = ()
    ) -> AsyncGenerator[StreamEvent]:
        for event in answer(f"{len(messages)} message, {len(tools)} tool"):
            yield event

    events = await collect(model, [weather_tool()])
    assert [e.text for e in of(events, TextDelta)] == ["1 message, 1 tool"]
    assert (events[-1], len(of(events, TurnStart))) == (Done(reason="answered"), 1)


async def test_stopping_early_closes_the_model_stream() -> None:
    model = ScriptedModel([answer("Tokyo.")])
    async with aclosing(
        run(model, tool_definitions=[], tool_executor=RecordingExecutor(), system_message=None, messages=ASK)
    ) as events:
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
    assert (events[-1], len(of(events, TurnStart))) == (Done(reason="answered"), 2)
    assert len(model.seen) == 2


async def test_an_abort_set_before_the_run_stops_it_before_the_model_is_called() -> None:
    abort = asyncio.Event()
    abort.set()
    model = ScriptedModel([answer("never")])
    events = await collect(model, [weather_tool()], abort=abort)

    assert events == [Done(reason="aborted")]  # no turn started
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
    assert [type(e).__name__ for e in events if isinstance(e, TurnStart | ToolMessageEvent | Done)] == [
        "TurnStart", "ToolMessageEvent", "ToolMessageEvent", "Done",
    ]
    assert (events[-1], len(of(events, TurnStart))) == (Done(reason="aborted"), 1)
    assert of(events, AssistantMessageEvent)[0].usage == usage  # the finished turn's usage is reported
    # every call made has its result: the conversation can be continued
    assert sorted((r.message.tool_call_id, r.message.content) for r in of(events, ToolMessageEvent)) == [
        ("c1", "Paris: 14 °C, light rain"), ("c2", "Stopping."),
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
    assert [r.message.content for r in of(events, ToolMessageEvent)] == ["Paris: 14 °C, light rain"]
    assert (events[-1], len(of(events, TurnStart))) == (Done(reason="aborted"), 1)


async def test_an_abort_set_during_the_answering_turn_still_answers() -> None:
    abort = asyncio.Event()

    async def model(
        *, system_message: str | None, messages: Sequence[ConversationMessage], tools: Sequence[ToolDefinition] = ()
    ) -> AsyncGenerator[StreamEvent]:
        for event in answer("Tokyo."):
            abort.set()
            yield event

    events = await collect(model, [], abort=abort)
    assert (events[-1], len(of(events, TurnStart))) == (Done(reason="answered"), 1)


async def test_an_abort_event_stays_set_for_later_runs() -> None:
    abort = asyncio.Event()
    model = ScriptedModel([calls(("c1", "stop", {})), answer("never")])
    tools = [stop_tool(abort)]

    first = await collect(model, tools, abort=abort)
    again = await collect(model, tools, abort=abort)
    assert (first[-1], len(of(first, TurnStart))) == (Done(reason="aborted"), 1)
    assert (again[-1], len(of(again, TurnStart))) == (Done(reason="aborted"), 0)  # still set: the caller owns it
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

    assert [r.message.content for r in of(events, ToolMessageEvent)] == ["Paris: 14 °C, light rain", "Tokyo: 22 °C, clear"]
    assert bodies[0]["tools"][0]["name"] == "get_weather"
    tool_results = bodies[1]["messages"][2]
    assert tool_results["role"] == "user"
    assert [block["type"] for block in tool_results["content"]] == ["tool_result", "tool_result"]
    assert (events[-1], len(of(events, TurnStart))) == (Done(reason="answered"), 2)
    assert all(event.usage is not None for event in of(events, AssistantMessageEvent))

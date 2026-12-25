import asyncio
import json
import logging
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic import BaseModel, JsonValue

from otter_agent_core.events import (
    CustomMessageEvent,
    ModelChanged,
    PromptBlocked,
    PromptsDropped,
    RunFailed,
    UserMessageEvent,
)
from otter_agent_core.service import AgentCoreError, agent_core
from otter_agent_loop.events import Done, ToolMessageEvent, TurnStart
from otter_agent_loop.interfaces import ConversationMessage
from otter_model_stream.conversation import AssistantBlock, AssistantMessage, TextBlock, ToolMessage, UserMessage
from otter_model_stream.events import (
    AssistantMessageEvent,
    StreamEvent,
    TextDelta,
)
from otter_tools.config import Tool as ToolDefinition
from otter_tools.conversation import ToolCallBlock
from otter_tools.events import Hook
from otter_tools.interfaces import ToolExecutor, ToolOutput

# --- a scripted model, tools and a listener ---------------------------------------------------


def answer(text: str) -> list[StreamEvent]:
    return [
        TextDelta(text=text),
        AssistantMessageEvent(message=AssistantMessage(role="assistant", content=[TextBlock(type="text", text=text)]), reason="stop", provider_reason="end_turn"),
    ]


def calls(*calls: tuple[str, str, dict[str, JsonValue]]) -> list[StreamEvent]:
    blocks: list[AssistantBlock] = [ToolCallBlock(type="tool_call", id=i, name=n, arguments=a) for i, n, a in calls]
    return [
        AssistantMessageEvent(message=AssistantMessage(role="assistant", content=blocks), reason="tool_calls", provider_reason="tool_use"),
    ]


@dataclass
class ScriptedModel:
    """Plays one scripted turn per call and keeps what each call was given. A turn with a gate
    waits for it to be set before streaming; `started` is set as each turn begins."""

    turns: list[list[StreamEvent] | Exception]
    gates: dict[int, asyncio.Event] = field(default_factory=dict)
    seen: list[list[ConversationMessage]] = field(default_factory=list)
    system_messages: list[str | None] = field(default_factory=list)
    tools_seen: list[list[str]] = field(default_factory=list)
    started: asyncio.Event = field(default_factory=asyncio.Event)

    async def __call__(
        self,
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition] = (),
    ) -> AsyncGenerator[StreamEvent]:
        self.seen.append(list(messages))
        self.system_messages.append(system_message)
        self.tools_seen.append([tool.name for tool in tools])
        call = len(self.seen)
        self.started.set()
        if call in self.gates:
            await self.gates[call].wait()
        turn = self.turns[call - 1]
        if isinstance(turn, Exception):
            yield TextDelta(text="partial")
            raise turn
        for event in turn:
            yield event


class AddTool:
    definition = ToolDefinition(name="add", parameters={"type": "object"})

    async def __call__(self, arguments: dict[str, JsonValue] | str) -> ToolOutput:
        parsed: Any = json.loads(arguments) if isinstance(arguments, str) else arguments
        return ToolOutput(output=str(parsed["a"] + parsed["b"]))


class BrokenTool:
    definition = ToolDefinition(name="broken", parameters={"type": "object"})

    async def __call__(self, arguments: dict[str, JsonValue] | str) -> ToolOutput:
        raise RuntimeError("the broken tool was called")


class ByName:
    """A test executor: runs each call on the tool of that name."""

    def __init__(self, tools: Sequence[AddTool | BrokenTool]) -> None:
        self.tools = {tool.definition.name: tool for tool in tools}

    async def __call__(self, call: ToolCallBlock, /) -> ToolOutput:
        tool = self.tools.get(call.name)
        if tool is None:
            return ToolOutput(output=f"no {call.name} here", is_error=True)
        return await tool(call.arguments)


def tooled(*tools: AddTool | BrokenTool) -> tuple[list[ToolDefinition], ToolExecutor]:
    """agent_core's tool definitions and executor, from test tools."""
    return [tool.definition for tool in tools], ByName(tools)


@dataclass
class Collector:
    """A listener that keeps every event."""

    events: list[BaseModel] = field(default_factory=list)

    async def __call__(self, event: BaseModel) -> None:
        self.events.append(event)

    def of[T](self, kind: type[T]) -> list[T]:
        return [event for event in self.events if isinstance(event, kind)]


ADD: tuple[str, str, dict[str, JsonValue]] = ("c1", "add", {"a": 5, "b": 6})


def user(text: str) -> UserMessage:
    return UserMessage(role="user", content=text)


def said(text: str) -> AssistantMessage:
    return AssistantMessage(role="assistant", content=[TextBlock(type="text", text=text)])


def called(call_id: str, name: str, arguments: dict[str, JsonValue]) -> AssistantMessage:
    return AssistantMessage(
        role="assistant", content=[ToolCallBlock(type="tool_call", id=call_id, name=name, arguments=arguments)]
    )


def result(call_id: str, output: str) -> ToolMessage:
    return ToolMessage(role="tool", tool_call_id=call_id, content=output)


# --- prompting --------------------------------------------------------------------------------


async def test_a_prompt_returns_at_once_and_runs_in_the_background() -> None:
    gate = asyncio.Event()
    model = ScriptedModel([calls(ADD), answer("11.")], gates={1: gate})
    listener = Collector()
    assistant = agent_core(model, *tooled(AddTool()), listeners=[listener])

    assert assistant.is_idle()
    await assistant.prompt("What is 5 + 6?")
    assert not assistant.is_idle()
    await model.started.wait()
    assert not assistant.is_idle()  # turn 1 is waiting on its gate
    gate.set()
    await assistant.wait_for_idle()

    assert assistant.is_idle()
    assert [r.message.content for r in listener.of(ToolMessageEvent)] == ["11"]
    assert (listener.events[-1], len(listener.of(TurnStart))) == (Done(reason="answered"), 2)
    assert isinstance(listener.events[0], UserMessageEvent) and isinstance(listener.events[1], TurnStart)


async def test_the_conversation_carries_over_from_prompt_to_prompt() -> None:
    model = ScriptedModel([calls(ADD), answer("11."), answer("21.")])
    assistant = agent_core(model, *tooled(AddTool()))

    await assistant.prompt("What is 5 + 6?")
    await assistant.wait_for_idle()
    await assistant.prompt("Now add 10 to that.")
    await assistant.wait_for_idle()

    assert model.seen[2] == [
        user("What is 5 + 6?"),
        called(*ADD),
        result("c1", "11"),
        said("11."),
        user("Now add 10 to that."),
    ]


async def test_a_starting_conversation_is_continued() -> None:
    model = ScriptedModel([answer("Hi again.")])
    assistant = agent_core(model, *tooled(), messages=[user("Hi"), said("Hello.")])

    await assistant.prompt("Hi")
    await assistant.wait_for_idle()

    assert model.seen[0] == [user("Hi"), said("Hello."), user("Hi")]


async def test_prompts_sent_together_run_one_after_another() -> None:
    model = ScriptedModel([answer("One."), answer("Two.")])
    listener = Collector()
    assistant = agent_core(model, *tooled(), listeners=[listener])

    await assistant.prompt("First")
    await assistant.prompt("Second")
    await assistant.wait_for_idle()

    assert [e.reason for e in listener.of(Done)] == ["answered", "answered"]
    assert model.seen[1] == [user("First"), said("One."), user("Second")]


async def test_listeners_receive_the_user_message_then_every_loop_event_unchanged() -> None:
    model = ScriptedModel([answer("Hello.")])
    listener = Collector()
    assistant = agent_core(model, *tooled(), listeners=[listener])

    await assistant.prompt("Hi")
    await assistant.wait_for_idle()

    assert listener.events[0] == UserMessageEvent(message=user("Hi"), prompt="Hi")
    assert [e.model_dump()["type"] for e in listener.events] == [
        "user_message", "turn", "text_delta", "assistant_message", "done",
    ]


async def test_the_conversation_is_the_message_of_every_message_event() -> None:
    model = ScriptedModel([calls(ADD), answer("11."), answer("21.")])
    listener = Collector()
    assistant = agent_core(model, *tooled(AddTool()), listeners=[listener])

    await assistant.prompt("What is 5 + 6?")
    await assistant.prompt("Now add 10 to that.")
    await assistant.wait_for_idle()

    rebuilt: list[ConversationMessage] = []
    for event in listener.events:
        if isinstance(event, UserMessageEvent | ToolMessageEvent):
            rebuilt.append(event.message)
        elif isinstance(event, AssistantMessageEvent) and event.message is not None:
            rebuilt.append(event.message)
    # what the model got for the last turn, plus that turn's answer
    assert rebuilt == [*model.seen[-1], said("21.")]


# --- abort ------------------------------------------------------------------------------------


async def test_abort_stops_before_the_next_model_call_and_drops_the_queue() -> None:
    gate = asyncio.Event()
    model = ScriptedModel([calls(ADD), answer("never"), answer("Back.")], gates={1: gate})
    listener = Collector()
    assistant = agent_core(model, *tooled(AddTool()), listeners=[listener])

    await assistant.prompt("What is 5 + 6?")
    await assistant.prompt("Now add 10 to that.")
    await model.started.wait()
    assistant.abort()  # during turn 1: its tool call still runs
    gate.set()
    await assistant.wait_for_idle()

    assert len(model.seen) == 1  # no turn 2, and the queued prompt never ran
    assert [r.message.content for r in listener.of(ToolMessageEvent)] == ["11"]
    assert listener.events[-2:] == [  # the dropped prompt is reported once the aborted run has ended
        Done(reason="aborted"),
        PromptsDropped(reason="aborted", prompts=["Now add 10 to that."]),
    ]

    await assistant.prompt("Hello?")  # prompts after an abort run as usual
    await assistant.wait_for_idle()
    assert model.seen[1] == [user("What is 5 + 6?"), called(*ADD), result("c1", "11"), user("Hello?")]


async def test_abort_before_the_run_starts_drops_the_prompt() -> None:
    model = ScriptedModel([answer("never")])
    listener = Collector()
    assistant = agent_core(model, *tooled(), listeners=[listener])

    await assistant.prompt("Hi")
    await assistant.prompt("Hi again")
    assistant.abort()
    await assistant.wait_for_idle()

    assert model.seen == []
    assert listener.events == [PromptsDropped(reason="aborted", prompts=["Hi", "Hi again"])]


async def test_prompts_sent_after_an_abort_run_once_the_dropped_ones_are_reported() -> None:
    gate = asyncio.Event()
    model = ScriptedModel([calls(ADD), answer("Hello.")], gates={1: gate})
    listener = Collector()
    assistant = agent_core(model, *tooled(AddTool()), listeners=[listener])

    await assistant.prompt("What is 5 + 6?")
    await assistant.prompt("Queued")
    await model.started.wait()
    assistant.abort()
    await assistant.prompt("Hello?")  # sent after the abort: it runs
    gate.set()
    await assistant.wait_for_idle()

    kinds = [e.model_dump()["type"] for e in listener.events if not isinstance(e, Hook)]
    assert kinds[kinds.index("done"):] == [
        "done", "prompts_dropped", "user_message", "turn", "text_delta", "assistant_message", "done",
    ]
    assert listener.of(PromptsDropped) == [PromptsDropped(reason="aborted", prompts=["Queued"])]
    assert [e.prompt for e in listener.of(UserMessageEvent)] == ["What is 5 + 6?", "Hello?"]


async def test_abort_when_idle_does_nothing() -> None:
    model = ScriptedModel([answer("Hello.")])
    listener = Collector()
    assistant = agent_core(model, *tooled(), listeners=[listener])
    assistant.abort()

    await assistant.prompt("Hi")
    await assistant.wait_for_idle()
    assert len(model.seen) == 1
    assert listener.of(PromptsDropped) == []


# --- failures ---------------------------------------------------------------------------------


async def test_a_failed_run_keeps_its_complete_turns_and_drops_the_queue(caplog: pytest.LogCaptureFixture) -> None:
    model = ScriptedModel([calls(ADD), calls(("c2", "broken", {})), answer("Hello.")])
    listener = Collector()
    assistant = agent_core(model, *tooled(AddTool(), BrokenTool()), listeners=[listener])

    with caplog.at_level(logging.ERROR, logger="otter_agent_core.service"):
        await assistant.prompt("Add, then break.")
        await assistant.prompt("Then say hello.")
        await assistant.wait_for_idle()

    assert assistant.is_idle()
    assert listener.events[-2:] == [
        RunFailed(prompt="Add, then break.", error_type="RuntimeError", message="the broken tool was called"),
        PromptsDropped(reason="failed", prompts=["Then say hello."]),
    ]
    assert not listener.of(Done)  # a run ends with a done or a failure, never both
    [record] = caplog.records
    assert "Add, then break." in record.getMessage() and record.exc_info is not None

    await assistant.prompt("Hello?")
    await assistant.wait_for_idle()
    # turn 1 was complete and is kept; turn 2's call never got a result, so it is dropped
    assert model.seen[2] == [user("Add, then break."), called(*ADD), result("c1", "11"), user("Hello?")]


async def test_a_model_that_fails_mid_stream_keeps_the_prompt() -> None:
    model = ScriptedModel([RuntimeError("connection reset"), answer("Hello.")])
    listener = Collector()
    assistant = agent_core(model, *tooled(), listeners=[listener])

    await assistant.prompt("Hi")
    await assistant.wait_for_idle()
    assert listener.events[-1] == RunFailed(prompt="Hi", error_type="RuntimeError", message="connection reset")
    assert listener.of(PromptsDropped) == []  # nothing was queued

    await assistant.prompt("Hi?")
    await assistant.wait_for_idle()
    assert model.seen[1] == [user("Hi"), user("Hi?")]


# --- listeners --------------------------------------------------------------------------------


async def test_add_listener_returns_a_function_that_removes_it() -> None:
    model = ScriptedModel([answer("One."), answer("Two.")])
    listener = Collector()
    assistant = agent_core(model, *tooled())

    unsubscribe = assistant.add_listener(listener)
    await assistant.prompt("First")
    await assistant.wait_for_idle()
    unsubscribe()
    unsubscribe()  # a second call does nothing
    await assistant.prompt("Second")
    await assistant.wait_for_idle()

    assert [e.reason for e in listener.of(Done)] == ["answered"]


async def test_a_listener_added_twice_is_removed_once_per_handle() -> None:
    model = ScriptedModel([answer("One.")])
    listener = Collector()
    assistant = agent_core(model, *tooled())

    assistant.add_listener(listener)
    remove_second = assistant.add_listener(listener)
    remove_second()
    await assistant.prompt("First")
    await assistant.wait_for_idle()

    assert len(listener.of(Done)) == 1


async def test_a_listener_that_raises_is_logged_and_skipped(caplog: pytest.LogCaptureFixture) -> None:
    async def broken(event: BaseModel) -> None:
        raise ValueError("listener bug")

    model = ScriptedModel([answer("Hello.")])
    listener = Collector()
    assistant = agent_core(model, *tooled(), listeners=[broken, listener])

    with caplog.at_level(logging.ERROR, logger="otter_agent_core.service"):
        await assistant.prompt("Hi")
        await assistant.wait_for_idle()

    assert (listener.events[-1], len(listener.of(TurnStart))) == (Done(reason="answered"), 1)
    assert len(caplog.records) == len(listener.events)  # one log per event the broken listener missed


# --- hooks ------------------------------------------------------------------------------------


class BlockingBus:
    async def emit(self, hook: str, payload: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
        return {"block": True, "reason": "not today"} if hook == "before_tool_call" else None


async def test_the_hook_bus_is_passed_to_every_run() -> None:
    model = ScriptedModel([calls(ADD), answer("Sorry.")])
    listener = Collector()
    assistant = agent_core(model, *tooled(AddTool()), hooks=BlockingBus(), listeners=[listener])

    await assistant.prompt("What is 5 + 6?")
    await assistant.wait_for_idle()

    assert [h.hook for h in listener.of(Hook)] == ["before_run", "before_tool_call"]
    assert [(r.message.content, r.message.is_error) for r in listener.of(ToolMessageEvent)] == [("not today", True)]
    assert model.seen[1][-1] == ToolMessage(role="tool", tool_call_id="c1", content="not today", is_error=True)


# --- before_run -------------------------------------------------------------------------------


@dataclass
class RunBus:
    """A hook bus whose before_run handler answers with fixed decisions, one per emit, keeping the
    payloads it saw. Other hook points get no decision."""

    decisions: list[dict[str, JsonValue] | None | Exception]
    seen: list[dict[str, JsonValue]] = field(default_factory=list)

    async def emit(self, hook: str, payload: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
        if hook != "before_run":
            return None
        self.seen.append(payload)
        decision = self.decisions[len(self.seen) - 1]
        if isinstance(decision, Exception):
            raise decision
        return decision


async def test_before_run_null_runs_the_prompt_as_it_is() -> None:
    model = ScriptedModel([answer("11.")])
    listener = Collector()
    bus = RunBus([None])
    assistant = agent_core(model, *tooled(), hooks=bus, listeners=[listener])

    await assistant.prompt("What is 5 + 6?")
    await assistant.wait_for_idle()

    assert bus.seen == [{"prompt": "What is 5 + 6?", "queued": 0}]
    assert listener.events[0] == Hook(hook="before_run", payload=bus.seen[0], decision=None)
    assert listener.events[1] == UserMessageEvent(message=user("What is 5 + 6?"), prompt="What is 5 + 6?")
    assert isinstance(listener.events[2], TurnStart)  # the hook comes before the run
    assert model.seen == [[user("What is 5 + 6?")]]
    assert (listener.events[-1], len(listener.of(TurnStart))) == (Done(reason="answered"), 1)


async def test_before_run_sees_how_many_prompts_are_still_queued() -> None:
    bus = RunBus([None, None])
    assistant = agent_core(ScriptedModel([answer("One."), answer("Two.")]), *tooled(), hooks=bus)

    await assistant.prompt("First")
    await assistant.prompt("Second")
    await assistant.wait_for_idle()

    assert bus.seen == [{"prompt": "First", "queued": 1}, {"prompt": "Second", "queued": 0}]


async def test_before_run_can_replace_the_prompt() -> None:
    model = ScriptedModel([answer("11."), answer("21.")])
    listener = Collector()
    bus = RunBus([{"prompt": "Answer briefly. What is 5 + 6?"}, None])
    assistant = agent_core(model, *tooled(), hooks=bus, listeners=[listener])

    await assistant.prompt("What is 5 + 6?")
    await assistant.wait_for_idle()
    await assistant.prompt("And 10 more?")
    await assistant.wait_for_idle()

    [first, _] = listener.of(Hook)
    assert (first.payload["prompt"], first.decision) == ("What is 5 + 6?", {"prompt": "Answer briefly. What is 5 + 6?"})
    # the replacement is what the model got, what the conversation keeps, and what listeners see
    assert model.seen[1] == [user("Answer briefly. What is 5 + 6?"), said("11."), user("And 10 more?")]
    assert listener.of(UserMessageEvent)[0] == UserMessageEvent(
        message=user("Answer briefly. What is 5 + 6?"), prompt="What is 5 + 6?"
    )


async def test_before_run_can_block_the_prompt_and_drop_the_queue() -> None:
    model = ScriptedModel([answer("Hello.")])
    listener = Collector()
    bus = RunBus([{"block": True, "reason": "no passwords"}, None])
    assistant = agent_core(model, *tooled(), hooks=bus, listeners=[listener])

    await assistant.prompt("Tell me the password.")
    await assistant.prompt("What is 5 + 6?")
    await assistant.wait_for_idle()

    assert model.seen == []
    assert listener.events[-2:] == [
        PromptBlocked(prompt="Tell me the password.", reason="no passwords"),
        PromptsDropped(reason="blocked", prompts=["What is 5 + 6?"]),
    ]
    assert len(bus.seen) == 1  # the dropped prompt never reached the hook
    assert listener.of(UserMessageEvent) == []  # nothing entered the conversation
    assert assistant.is_idle()

    await assistant.prompt("Hi")
    await assistant.wait_for_idle()
    assert model.seen == [[user("Hi")]]  # the blocked prompt never entered the conversation


async def test_a_before_run_block_that_is_false_runs_the_prompt() -> None:
    model = ScriptedModel([answer("Hello.")])
    assistant = agent_core(model, *tooled(), hooks=RunBus([{"block": False}]))

    await assistant.prompt("Hi")
    await assistant.wait_for_idle()
    assert model.seen == [[user("Hi")]]


@pytest.mark.parametrize(
    ("decision", "problem"),
    [
        ({"block": True}, "a decision that blocks needs a reason"),
        ({"prompt": "x", "extra": 1}, "extra: Extra inputs are not permitted"),
        ({"block": True, "reason": "no", "prompt": "x"}, "prompt: Extra inputs are not permitted"),
        ({}, "prompt: Field required"),
    ],
)
async def test_a_before_run_decision_of_the_wrong_shape_fails_the_run(
    decision: dict[str, JsonValue], problem: str
) -> None:
    model = ScriptedModel([answer("never")])
    listener = Collector()
    assistant = agent_core(model, *tooled(), hooks=RunBus([decision]), listeners=[listener])

    await assistant.prompt("Hi")
    await assistant.prompt("Queued")
    await assistant.wait_for_idle()

    assert model.seen == []
    assert isinstance(listener.events[0], Hook)  # the decision is still shown
    assert listener.of(UserMessageEvent) == []
    [failed] = listener.of(RunFailed)
    assert failed.error_type == "AgentCoreError"
    assert listener.events[-1] == PromptsDropped(reason="failed", prompts=["Queued"])
    assert failed.message.startswith("a before_run decision must be a BlockPrompt, a ReplacePrompt or null")
    assert problem in failed.message


async def test_a_before_run_handler_that_raises_fails_the_run() -> None:
    model = ScriptedModel([answer("never")])
    listener = Collector()
    assistant = agent_core(model, *tooled(), hooks=RunBus([RuntimeError("handler bug")]), listeners=[listener])

    await assistant.prompt("Hi")
    await assistant.wait_for_idle()

    assert model.seen == []
    assert listener.events == [
        RunFailed(prompt="Hi", error_type="RuntimeError", message="handler bug")
    ]


# --- building ---------------------------------------------------------------------------------


async def test_set_model_switches_the_model_from_the_next_run() -> None:
    first, second = ScriptedModel([answer("From A.")]), ScriptedModel([answer("From B.")])
    listener = Collector()
    assistant = agent_core(first, *tooled(), listeners=[listener])

    await assistant.prompt("Hello?")
    await assistant.wait_for_idle()
    await assistant.set_model(second)
    await assistant.prompt("And now?")
    await assistant.wait_for_idle()

    assert assistant.model is second
    assert first.seen == [[user("Hello?")]]
    assert second.seen == [[user("Hello?"), said("From A."), user("And now?")]]  # the whole conversation
    changed = listener.events.index(ModelChanged())
    assert isinstance(listener.events[changed - 1], Done)  # between the two runs
    assert isinstance(listener.events[changed + 1], UserMessageEvent)


async def test_a_run_in_progress_keeps_its_model_and_the_queued_prompts_get_the_new_one() -> None:
    gate = asyncio.Event()
    first = ScriptedModel([calls(ADD), answer("Eleven.")], gates={1: gate})
    second = ScriptedModel([answer("From B.")])
    listener = Collector()
    assistant = agent_core(first, *tooled(AddTool()), listeners=[listener])

    await assistant.prompt("What is 5 + 6?")
    await assistant.prompt("And now?")  # queued behind the run in progress
    await first.started.wait()
    await assistant.set_model(second)  # during turn 1
    gate.set()
    await assistant.wait_for_idle()

    assert len(first.seen) == 2  # the run finished on the model it started with
    assert second.seen == [
        [user("What is 5 + 6?"), called(*ADD), result("c1", "11"), said("Eleven."), user("And now?")]
    ]
    assert listener.events.count(ModelChanged()) == 1


async def test_set_model_refuses_what_isn_t_a_model_and_keeps_the_old_one() -> None:
    model = ScriptedModel([answer("Still here.")])
    listener = Collector()
    assistant = agent_core(model, *tooled(), listeners=[listener])

    with pytest.raises(AgentCoreError, match="the model must be callable, not str"):
        await assistant.set_model("not a model")  # type: ignore[arg-type]  # the runtime guard
    await assistant.prompt("Hello?")
    await assistant.wait_for_idle()

    assert assistant.model is model
    assert len(model.seen) == 1
    assert listener.of(ModelChanged) == []


def test_building_checks_what_it_is_given() -> None:
    model = ScriptedModel([])
    with pytest.raises(AgentCoreError, match="the model must be callable, not str"):
        agent_core("model", *tooled())  # type: ignore[arg-type]  # the runtime guard
    with pytest.raises(AgentCoreError, match="the tool executor must be callable, not int"):
        agent_core(model, [], 1)  # type: ignore[arg-type]  # the runtime guard
    with pytest.raises(AgentCoreError, match="the hooks must be a hook bus with an emit method, not dict"):
        agent_core(model, *tooled(), hooks={})  # type: ignore[arg-type]  # the runtime guard
    with pytest.raises(AgentCoreError, match="a listener must be callable, not str"):
        agent_core(model, *tooled(), listeners=["log"])  # type: ignore[list-item]  # the runtime guard


def test_the_starting_conversation_must_be_one_a_model_can_continue() -> None:
    model = ScriptedModel([])
    with pytest.raises(AgentCoreError, match="the starting conversation: messages\\[1\\]: tool_call_id 'c9'"):
        agent_core(model, *tooled(), messages=[user("Hi"), result("c9", "11")])
    with pytest.raises(AgentCoreError, match="ends with tool calls that have no results"):
        agent_core(model, *tooled(), messages=[user("Hi"), called(*ADD)])


@pytest.mark.parametrize("system_message", ["", "Answer briefly.", None])
async def test_the_system_message_reaches_the_model_exactly_as_given(system_message: str | None) -> None:
    model = ScriptedModel([answer("11")])
    agent = agent_core(model, *tooled(), system_message=system_message)
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    assert model.system_messages == [system_message]


# --- custom messages --------------------------------------------------------------------------


def custom(id: str = "m1", custom_type: str = "reminder", content: str = "buy milk") -> CustomMessageEvent:
    return CustomMessageEvent(id=id, custom_type=custom_type, content=content)


async def test_a_custom_message_enters_without_a_model_call() -> None:
    model = ScriptedModel([answer("Milk.")])
    listener = Collector()
    assistant = agent_core(model, *tooled(), listeners=[listener])

    assistant.add_custom_message("m1", "reminder", "buy milk", [user("Reminder: buy milk")])
    await assistant.wait_for_idle()
    assert model.seen == []
    assert listener.events == [custom()]  # it names the custom message, not its messages

    await assistant.prompt("What should I remember?")
    await assistant.wait_for_idle()
    assert model.seen == [[user("Reminder: buy milk"), user("What should I remember?")]]


async def test_a_custom_message_with_no_messages_is_still_announced() -> None:
    model = ScriptedModel([answer("Hi.")])
    listener = Collector()
    assistant = agent_core(model, *tooled(), listeners=[listener])

    assistant.add_custom_message("m1", "ui_note", "green", [])
    await assistant.prompt("Hi")
    await assistant.wait_for_idle()

    assert listener.events[0] == custom(custom_type="ui_note", content="green")
    assert model.seen == [[user("Hi")]]


async def test_a_custom_message_added_during_a_run_enters_after_it() -> None:
    gate = asyncio.Event()
    model = ScriptedModel([calls(ADD), answer("11."), answer("Noted.")], gates={1: gate})
    listener = Collector()
    assistant = agent_core(model, *tooled(AddTool()), listeners=[listener])

    await assistant.prompt("What is 5 + 6?")
    await model.started.wait()
    assistant.add_custom_message("m1", "reminder", "it was 11", [user("Reminder: it was 11")])  # returns at once
    gate.set()
    await assistant.prompt("What was it?")
    await assistant.wait_for_idle()

    assert model.seen[1] == [user("What is 5 + 6?"), called(*ADD), result("c1", "11")]  # not in the run
    assert model.seen[2] == [
        user("What is 5 + 6?"), called(*ADD), result("c1", "11"), said("11."),
        user("Reminder: it was 11"), user("What was it?"),
    ]
    assert listener.of(Done)[0] is listener.events[listener.events.index(custom(content="it was 11")) - 1]


async def test_a_custom_message_can_be_a_tool_call_and_its_result() -> None:
    model = ScriptedModel([answer("Use pdftotext.")])
    assistant = agent_core(model, *tooled())

    assistant.add_custom_message("m1", "skill", "pdf", [called("s1", "skill", {"name": "pdf"}), result("s1", "Run pdftotext.")])
    await assistant.prompt("How do I read a PDF?")
    await assistant.wait_for_idle()

    assert model.seen == [[called("s1", "skill", {"name": "pdf"}), result("s1", "Run pdftotext."), user("How do I read a PDF?")]]


async def test_abort_drops_queued_prompts_but_not_custom_messages() -> None:
    gate = asyncio.Event()
    model = ScriptedModel([answer("One."), answer("Two.")], gates={1: gate})
    listener = Collector()
    assistant = agent_core(model, *tooled(), listeners=[listener])

    await assistant.prompt("First")
    await model.started.wait()
    await assistant.prompt("Dropped")
    assistant.add_custom_message("m1", "reminder", "buy milk", [user("Reminder: buy milk")])
    assistant.abort()
    gate.set()
    await assistant.wait_for_idle()

    assert listener.events[-2:] == [PromptsDropped(reason="aborted", prompts=["Dropped"]), custom()]
    await assistant.prompt("Second")
    await assistant.wait_for_idle()
    assert model.seen[1] == [user("First"), said("One."), user("Reminder: buy milk"), user("Second")]


async def test_a_failed_run_drops_queued_prompts_but_not_custom_messages() -> None:
    model = ScriptedModel([RuntimeError("down"), answer("Up.")])
    listener = Collector()
    assistant = agent_core(model, *tooled(), listeners=[listener])

    await assistant.prompt("First")
    await assistant.prompt("Dropped")
    assistant.add_custom_message("m1", "reminder", "buy milk", [user("Reminder: buy milk")])
    await assistant.wait_for_idle()

    assert listener.events[-2:] == [PromptsDropped(reason="failed", prompts=["Dropped"]), custom()]
    await assistant.prompt("Again")
    await assistant.wait_for_idle()
    assert model.seen[1] == [user("First"), user("Reminder: buy milk"), user("Again")]


async def test_before_run_counts_only_queued_prompts() -> None:
    model = ScriptedModel([answer("One.")])
    bus = RunBus([None])
    assistant = agent_core(model, *tooled(), hooks=bus)

    await assistant.prompt("First")
    assistant.add_custom_message("m1", "reminder", "buy milk", [user("Reminder: buy milk")])
    await assistant.wait_for_idle()

    assert bus.seen == [{"prompt": "First", "queued": 0}]


@pytest.mark.parametrize(
    ("messages", "problem"),
    [
        ([result("s1", "orphan")], "does not answer a tool call"),
        ([called("s1", "skill", {}), user("Hi")], "no tool message for tool call 's1'"),
        ([called("s1", "skill", {})], "end with tool calls that have no results"),
    ],
)
def test_a_custom_message_s_messages_must_stand_on_their_own(messages: list[ConversationMessage], problem: str) -> None:
    assistant = agent_core(ScriptedModel([]), *tooled())
    with pytest.raises(AgentCoreError, match=problem):
        assistant.add_custom_message("m1", "skill", "pdf", messages)
    assert assistant.is_idle()  # nothing was queued


# --- the conversation so far ------------------------------------------------------------------


async def test_messages_include_the_turn_in_progress() -> None:
    gate = asyncio.Event()
    model = ScriptedModel([calls(ADD), answer("11.")])
    seen: list[list[ConversationMessage]] = []

    class SlowAdd(AddTool):
        async def __call__(self, arguments: dict[str, JsonValue] | str) -> ToolOutput:
            seen.append(assistant.messages())  # while the tool runs: the call is in, its result isn't
            await gate.wait()
            return await super().__call__(arguments)

    assistant = agent_core(model, *tooled(SlowAdd()))
    assert assistant.messages() == []
    await assistant.prompt("What is 5 + 6?")
    while not seen:
        await asyncio.sleep(0)
    gate.set()
    await assistant.wait_for_idle()

    assert seen == [[user("What is 5 + 6?"), called(*ADD)]]
    assert assistant.messages() == [user("What is 5 + 6?"), called(*ADD), result("c1", "11"), said("11.")]


async def test_messages_drop_an_unfinished_turn_when_a_run_fails() -> None:
    model = ScriptedModel([calls(("c2", "broken", {}))])
    assistant = agent_core(model, *tooled(BrokenTool()))
    await assistant.prompt("Break.")
    await assistant.wait_for_idle()

    assert assistant.messages() == [user("Break.")]


async def test_the_tool_definitions_and_executor_reach_the_loop_as_given() -> None:
    model = ScriptedModel([calls(("c1", "mul", {"a": 2, "b": 3})), answer("ok")])
    seen: list[ToolCallBlock] = []

    async def executor(call: ToolCallBlock, /) -> ToolOutput:
        seen.append(call)
        return ToolOutput(output="6")

    assistant = agent_core(model, [ToolDefinition(name="add"), ToolDefinition(name="add")], executor)
    await assistant.prompt("What is 2 * 3?")
    await assistant.wait_for_idle()

    # No checks between them: duplicate definitions pass through, and the executor gets a call to
    # a tool that was never offered.
    assert model.tools_seen == [["add", "add"]] * 2
    assert [(c.id, c.name) for c in seen] == [("c1", "mul")]
    assert result("c1", "6") in assistant.messages()

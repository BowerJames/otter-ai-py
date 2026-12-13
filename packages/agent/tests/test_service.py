import asyncio
import json
import logging
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic import BaseModel, JsonValue

from otter_agent.events import RunFailed
from otter_agent.service import AgentError, agent
from otter_agent_loop.events import Done, Hook, ToolResult, Transcript, TurnStart
from otter_agent_loop.interfaces import ConversationMessage, ToolDefinition, ToolOutput
from otter_model_stream.config import AssistantMessage, TextBlock, ToolCallBlock, ToolMessage, UserMessage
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
)

# --- a scripted model, tools and a listener ---------------------------------------------------


def answer(text: str) -> list[StreamEvent]:
    return [
        TextDelta(text=text),
        Message(message=ReplyMessage(content=[ReplyText(text=text)])),
        Finish(reason="stop", provider_reason="end_turn"),
    ]


def calls(*calls: tuple[str, str, dict[str, JsonValue]]) -> list[StreamEvent]:
    blocks: list[ReplyBlock] = [ReplyToolCall(id=i, name=n, arguments=a) for i, n, a in calls]
    return [
        *(ToolCall(id=i, name=n, arguments=a) for i, n, a in calls),
        Message(message=ReplyMessage(content=blocks)),
        Finish(reason="tool_calls", provider_reason="tool_use"),
    ]


@dataclass
class ScriptedModel:
    """Plays one scripted turn per call and keeps what each call was given. A turn with a gate
    waits for it to be set before streaming; `started` is set as each turn begins."""

    turns: list[list[StreamEvent] | Exception]
    gates: dict[int, asyncio.Event] = field(default_factory=dict)
    seen: list[list[ConversationMessage]] = field(default_factory=list)
    started: asyncio.Event = field(default_factory=asyncio.Event)

    async def __call__(
        self,
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition] = (),
    ) -> AsyncGenerator[StreamEvent]:
        self.seen.append(list(messages))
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
    assistant = agent(model, [AddTool()], listeners=[listener])

    assert assistant.is_idle()
    await assistant.prompt("What is 5 + 6?")
    assert not assistant.is_idle()
    await model.started.wait()
    assert not assistant.is_idle()  # turn 1 is waiting on its gate
    gate.set()
    await assistant.wait_for_idle()

    assert assistant.is_idle()
    assert [r.output for r in listener.of(ToolResult)] == ["11"]
    assert listener.events[-1] == Done(reason="answered", turns=2)
    assert isinstance(listener.events[0], TurnStart)


async def test_the_conversation_carries_over_from_prompt_to_prompt() -> None:
    model = ScriptedModel([calls(ADD), answer("11."), answer("21.")])
    assistant = agent(model, [AddTool()])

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
    assistant = agent(model, messages=[user("Hi"), said("Hello.")])

    await assistant.prompt("Hi")
    await assistant.wait_for_idle()

    assert model.seen[0] == [user("Hi"), said("Hello."), user("Hi")]


async def test_prompts_sent_together_run_one_after_another() -> None:
    model = ScriptedModel([answer("One."), answer("Two.")])
    listener = Collector()
    assistant = agent(model, listeners=[listener])

    await assistant.prompt("First")
    await assistant.prompt("Second")
    await assistant.wait_for_idle()

    assert [e.reason for e in listener.of(Done)] == ["answered", "answered"]
    assert model.seen[1] == [user("First"), said("One."), user("Second")]


async def test_listeners_receive_every_loop_event_unchanged() -> None:
    model = ScriptedModel([answer("Hello.")])
    listener = Collector()
    assistant = agent(model, listeners=[listener])

    await assistant.prompt("Hi")
    await assistant.wait_for_idle()

    assert [type(e).__name__ for e in listener.events] == [
        "TurnStart", "TextDelta", "Message", "Finish", "Transcript", "Done",
    ]
    assert listener.of(Transcript)[0].messages == [user("Hi"), said("Hello.")]


# --- abort ------------------------------------------------------------------------------------


async def test_abort_stops_before_the_next_model_call_and_drops_the_queue() -> None:
    gate = asyncio.Event()
    model = ScriptedModel([calls(ADD), answer("never"), answer("Back.")], gates={1: gate})
    listener = Collector()
    assistant = agent(model, [AddTool()], listeners=[listener])

    await assistant.prompt("What is 5 + 6?")
    await assistant.prompt("Now add 10 to that.")
    await model.started.wait()
    assistant.abort()  # during turn 1: its tool call still runs
    gate.set()
    await assistant.wait_for_idle()

    assert len(model.seen) == 1  # no turn 2, and the queued prompt never ran
    assert [r.output for r in listener.of(ToolResult)] == ["11"]
    assert listener.events[-1] == Done(reason="aborted", turns=1)

    await assistant.prompt("Hello?")  # prompts after an abort run as usual
    await assistant.wait_for_idle()
    assert model.seen[1] == [user("What is 5 + 6?"), called(*ADD), result("c1", "11"), user("Hello?")]


async def test_abort_before_the_run_starts_drops_the_prompt() -> None:
    model = ScriptedModel([answer("never")])
    listener = Collector()
    assistant = agent(model, listeners=[listener])

    await assistant.prompt("Hi")
    assistant.abort()
    await assistant.wait_for_idle()

    assert model.seen == [] and listener.events == []


async def test_abort_when_idle_does_nothing() -> None:
    model = ScriptedModel([answer("Hello.")])
    assistant = agent(model)
    assistant.abort()

    await assistant.prompt("Hi")
    await assistant.wait_for_idle()
    assert len(model.seen) == 1


# --- failures ---------------------------------------------------------------------------------


async def test_a_failed_run_keeps_its_complete_turns_and_drops_the_queue(caplog: pytest.LogCaptureFixture) -> None:
    model = ScriptedModel([calls(ADD), calls(("c2", "broken", {})), answer("Hello.")])
    listener = Collector()
    assistant = agent(model, [AddTool(), BrokenTool()], listeners=[listener])

    with caplog.at_level(logging.ERROR, logger="otter_agent.service"):
        await assistant.prompt("Add, then break.")
        await assistant.prompt("Then say hello.")
        await assistant.wait_for_idle()

    assert assistant.is_idle()
    assert listener.events[-1] == RunFailed(
        prompt="Add, then break.",
        error_type="RuntimeError",
        message="the broken tool was called",
        cleared=["Then say hello."],
    )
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
    assistant = agent(model, listeners=[listener])

    await assistant.prompt("Hi")
    await assistant.wait_for_idle()
    [failed] = listener.of(RunFailed)
    assert (failed.error_type, failed.message, failed.cleared) == ("RuntimeError", "connection reset", [])

    await assistant.prompt("Hi?")
    await assistant.wait_for_idle()
    assert model.seen[1] == [user("Hi"), user("Hi?")]


# --- listeners --------------------------------------------------------------------------------


async def test_add_listener_returns_a_function_that_removes_it() -> None:
    model = ScriptedModel([answer("One."), answer("Two.")])
    listener = Collector()
    assistant = agent(model)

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
    assistant = agent(model)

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
    assistant = agent(model, listeners=[broken, listener])

    with caplog.at_level(logging.ERROR, logger="otter_agent.service"):
        await assistant.prompt("Hi")
        await assistant.wait_for_idle()

    assert listener.events[-1] == Done(reason="answered", turns=1)
    assert len(caplog.records) == len(listener.events)  # one log per event the broken listener missed


# --- hooks ------------------------------------------------------------------------------------


class BlockingBus:
    async def emit(self, hook: str, payload: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
        return {"block": True, "reason": "not today"} if hook == "before_tool_call" else None


async def test_the_hook_bus_is_passed_to_every_run() -> None:
    model = ScriptedModel([calls(ADD), answer("Sorry.")])
    listener = Collector()
    assistant = agent(model, [AddTool()], hooks=BlockingBus(), listeners=[listener])

    await assistant.prompt("What is 5 + 6?")
    await assistant.wait_for_idle()

    assert [h.hook for h in listener.of(Hook)] == ["before_tool_call"]
    assert [(r.output, r.is_error) for r in listener.of(ToolResult)] == [("not today", True)]
    assert model.seen[1][-1] == ToolMessage(role="tool", tool_call_id="c1", content="not today", is_error=True)


# --- building ---------------------------------------------------------------------------------


def test_building_checks_what_it_is_given() -> None:
    model = ScriptedModel([])
    with pytest.raises(AgentError, match="the model must be callable, not str"):
        agent("model")  # type: ignore[arg-type]  # the runtime guard
    with pytest.raises(AgentError, match="a tool must be callable and have a definition, not int"):
        agent(model, [1])  # type: ignore[list-item]  # the runtime guard
    with pytest.raises(AgentError, match="two tools are named 'add'"):
        agent(model, [AddTool(), AddTool()])
    with pytest.raises(AgentError, match="the hooks must be a hook bus with an emit method, not dict"):
        agent(model, hooks={})  # type: ignore[arg-type]  # the runtime guard
    with pytest.raises(AgentError, match="a listener must be callable, not str"):
        agent(model, listeners=["log"])  # type: ignore[list-item]  # the runtime guard


def test_the_starting_conversation_must_be_one_a_model_can_continue() -> None:
    model = ScriptedModel([])
    with pytest.raises(AgentError, match="the starting conversation: messages\\[1\\]: tool_call_id 'c9'"):
        agent(model, messages=[user("Hi"), result("c9", "11")])
    with pytest.raises(AgentError, match="ends with tool calls that have no results"):
        agent(model, messages=[user("Hi"), called(*ADD)])

import json
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import BaseModel, JsonValue

from otter_agent_core.events import RunFailed
from otter_agent_loop.interfaces import ConversationMessage, ToolDefinition, ToolOutput
from otter_agent_session.conversation import MessageEntry, SessionEntry, SessionStart
from otter_agent_session.service import AgentSessionError, agent_session, rebuild
from otter_model_stream.conversation import AssistantBlock, AssistantMessage, TextBlock, ToolCallBlock, ToolMessage, UserMessage
from otter_model_stream.events import AssistantMessageEvent, StreamEvent, TextDelta

# --- a store, a scripted model and tools ------------------------------------------------------


class MemoryStore:
    def __init__(self, entries: Sequence[SessionEntry] = ()) -> None:
        self.kept: list[SessionEntry] = list(entries)

    async def entries(self) -> list[SessionEntry]:
        return list(self.kept)

    async def append(self, entry: SessionEntry) -> None:
        self.kept.append(entry)


def reply(text: str) -> AssistantMessage:
    return AssistantMessage(role="assistant", content=[TextBlock(type="text", text=text)])


def answer(text: str) -> list[StreamEvent]:
    return [TextDelta(text=text), AssistantMessageEvent(message=reply(text), reason="stop", provider_reason="end_turn")]


def calling(*calls: tuple[str, str, dict[str, JsonValue]]) -> AssistantMessage:
    blocks: list[AssistantBlock] = [ToolCallBlock(type="tool_call", id=i, name=n, arguments=a) for i, n, a in calls]
    return AssistantMessage(role="assistant", content=blocks)


def calls(*calls: tuple[str, str, dict[str, JsonValue]]) -> list[StreamEvent]:
    return [AssistantMessageEvent(message=calling(*calls), reason="tool_calls", provider_reason="tool_use")]


def user(text: str) -> UserMessage:
    return UserMessage(role="user", content=text)


def result(call_id: str, content: str) -> ToolMessage:
    return ToolMessage(role="tool", tool_call_id=call_id, content=content)


START = SessionStart(started=datetime(2026, 12, 14, 10, tzinfo=UTC))


def session(*messages: ConversationMessage) -> list[SessionEntry]:
    return [START, *(MessageEntry(message=message) for message in messages)]


@dataclass
class ScriptedModel:
    turns: list[list[StreamEvent]]
    seen: list[list[ConversationMessage]] = field(default_factory=list)

    async def __call__(
        self,
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition] = (),
    ) -> AsyncGenerator[StreamEvent]:
        self.seen.append(list(messages))
        for event in self.turns[len(self.seen) - 1]:
            yield event


class AddTool:
    definition = ToolDefinition(name="add", parameters={"type": "object"})

    async def __call__(self, arguments: dict[str, JsonValue] | str) -> ToolOutput:
        parsed: Any = json.loads(arguments) if isinstance(arguments, str) else arguments
        return ToolOutput(output=str(parsed["a"] + parsed["b"]))


class BrokenTool:
    definition = ToolDefinition(name="broken", parameters={"type": "object"})

    async def __call__(self, arguments: dict[str, JsonValue] | str) -> ToolOutput:
        raise RuntimeError("the tool broke")


def messages(store: MemoryStore) -> list[ConversationMessage]:
    return [entry.message for entry in store.kept if isinstance(entry, MessageEntry)]


# --- a new session ----------------------------------------------------------------------------


async def test_a_new_session_starts_with_its_session_entry() -> None:
    store = MemoryStore()
    before = datetime.now(UTC)
    await agent_session(ScriptedModel([]), store)

    [start] = store.kept
    assert isinstance(start, SessionStart) and start.version == 1
    assert before <= start.started <= datetime.now(UTC)


async def test_each_message_is_recorded_as_it_is_added() -> None:
    store = MemoryStore()
    model = ScriptedModel([calls(("c1", "add", {"a": 5, "b": 6})), answer("11")])
    agent = await agent_session(model, store, [AddTool()])
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    assert messages(store) == [
        user("What is 5 + 6?"),
        calling(("c1", "add", {"a": 5, "b": 6})),
        result("c1", "11"),
        reply("11"),
    ]


async def test_an_empty_turn_is_not_recorded() -> None:
    store = MemoryStore()
    model = ScriptedModel([[AssistantMessageEvent(message=None, reason="stop", provider_reason="end_turn")]])
    agent = await agent_session(model, store)
    await agent.prompt("Hi")
    await agent.wait_for_idle()

    assert messages(store) == [user("Hi")]


async def test_the_store_has_each_message_before_listeners_see_it() -> None:
    store = MemoryStore()
    recorded_first: list[bool] = []

    async def listener(event: BaseModel) -> None:
        message = getattr(event, "message", None)
        if message is not None:
            recorded_first.append(messages(store)[-1] == message)

    agent = await agent_session(ScriptedModel([answer("Hello.")]), store, listeners=[listener])
    await agent.prompt("Hi")
    await agent.wait_for_idle()

    assert recorded_first == [True, True]


async def test_what_before_run_replaces_is_what_is_recorded() -> None:
    class Prefix:
        async def emit(self, hook: str, payload: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
            return {"prompt": f"Answer briefly. {payload['prompt']}"} if hook == "before_run" else None

    store = MemoryStore()
    agent = await agent_session(ScriptedModel([answer("11")]), store, hooks=Prefix())
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    assert messages(store)[0] == user("Answer briefly. What is 5 + 6?")


# --- rebuilding -------------------------------------------------------------------------------


async def test_a_session_is_rebuilt_from_its_entries() -> None:
    store = MemoryStore(session(user("What is 5 + 6?"), reply("11")))
    model = ScriptedModel([answer("21")])
    agent = await agent_session(model, store, system_message="Answer briefly.")
    await agent.prompt("Now add 10.")
    await agent.wait_for_idle()

    assert model.seen == [[user("What is 5 + 6?"), reply("11"), user("Now add 10.")]]
    assert store.kept[0] == START  # no second session entry
    assert messages(store) == [user("What is 5 + 6?"), reply("11"), user("Now add 10."), reply("21")]


async def test_switching_models_is_building_again_on_the_same_store() -> None:
    store = MemoryStore()
    first = ScriptedModel([calls(("c1", "add", {"a": 5, "b": 6})), answer("11")])
    agent = await agent_session(first, store, [AddTool()])
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    second = ScriptedModel([answer("21")])
    agent = await agent_session(second, store, [AddTool()])
    await agent.prompt("Now add 10.")
    await agent.wait_for_idle()

    # the second model gets exactly the conversation the first one built
    assert second.seen == [[*first.seen[-1], reply("11"), user("Now add 10.")]]


async def test_a_failed_run_rebuilds_to_the_conversation_the_agent_kept() -> None:
    store = MemoryStore()
    model = ScriptedModel([
        calls(("c1", "add", {"a": 1, "b": 2}), ("c2", "broken", {})),
        answer("Again."),
    ])
    failures: list[RunFailed] = []

    async def listener(event: BaseModel) -> None:
        if isinstance(event, RunFailed):
            failures.append(event)

    agent = await agent_session(model, store, [AddTool(), BrokenTool()], listeners=[listener])
    await agent.prompt("Use both tools.")
    await agent.wait_for_idle()
    assert failures  # the store has the unfinished turn: the assistant message, perhaps c1's result

    await agent.prompt("Try again.")
    await agent.wait_for_idle()
    live = model.seen[-1]  # the conversation the agent kept, plus the new prompt

    assert live == [user("Use both tools."), user("Try again.")]
    assert rebuild(store.kept)[: len(live)] == live


def test_rebuild_drops_every_turn_whose_tool_calls_lack_results() -> None:
    call = calling(("c1", "add", {}), ("c2", "add", {}))
    entries = session(
        user("one"), call, result("c1", "1"),         # unfinished: c2 never answered
        user("two"), calling(("c3", "add", {})), result("c3", "3"), reply("done"),
        user("three"), calling(("c4", "add", {})),     # unfinished, at the end
    )
    assert rebuild(entries) == [
        user("one"),
        user("two"), calling(("c3", "add", {})), result("c3", "3"), reply("done"),
        user("three"),
    ]


# --- what is refused --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("entries", "problem"),
    [
        ([MessageEntry(message=user("Hi"))], "must start with its session entry"),
        ([START, START], "entries[1]: a second session entry"),
        ([START, MessageEntry(message=result("c1", "1"))], "entries[1]: a tool message that answers no tool call"),
        (
            session(calling(("c1", "add", {})), result("c9", "1")),
            "does not answer a tool call",
        ),
    ],
)
async def test_entries_a_session_cant_be_rebuilt_from(entries: list[SessionEntry], problem: str) -> None:
    with pytest.raises(AgentSessionError) as raised:
        await agent_session(ScriptedModel([]), MemoryStore(entries))
    assert problem in str(raised.value)


async def test_a_store_needs_entries_and_append() -> None:
    with pytest.raises(AgentSessionError, match="the store must have entries and append methods, not list"):
        await agent_session(ScriptedModel([]), [])  # type: ignore[arg-type]  # deliberately not a store

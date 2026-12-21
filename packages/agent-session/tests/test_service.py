import asyncio
import gc
import inspect
import json
import logging
import re
from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import BaseModel, JsonValue

from otter_agent_core.events import CustomMessageEvent, ModelChanged, RunFailed
from otter_agent_core.service import AgentCoreError
from otter_agent_loop.config import Limits
from otter_agent_loop.interfaces import ConversationMessage, ToolDefinition, ToolOutput
from otter_agent_session.conversation import (
    CUSTOM_MESSAGE,
    MESSAGE,
    SESSION,
    CustomMessageEntry,
    MessageEntry,
    SessionStart,
)
from otter_agent_session.interfaces import (
    Key,
    CommandHandler,
    CustomAssistantText,
    CustomToolCall,
    CustomUserText,
    Extension,
    ExtensionCommandContext,
    ExtensionContext,
    ExtensionTool,
    Formatter,
    HookContext,
    RunContext,
    SessionEntry,
)
from otter_agent_session.service import AgentSessionError, agent_session, extension_factory, rebuild, with_extensions
from otter_core.errors import OtterError
from otter_hooks.interfaces import Decision, Payload
from otter_model_stream.conversation import AssistantBlock, AssistantMessage, TextBlock, ToolCallBlock, ToolMessage, UserMessage
from otter_model_stream.events import AssistantMessageEvent, StreamEvent, TextDelta

# --- a store, a scripted model and tools ------------------------------------------------------


class MemoryStore:
    def __init__(self, entries: Sequence[SessionEntry] = ()) -> None:
        self.kept: list[SessionEntry] = list(entries)

    async def entries(self) -> list[SessionEntry]:
        return list(self.kept)

    async def append(self, type: str, data: JsonValue) -> None:
        self.kept.append(SessionEntry(type=type, data=data))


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


def entry(type: str, shape: BaseModel) -> SessionEntry:
    """An entry as a store keeps it: a type and the shape's fields as JSON."""
    return SessionEntry(type=type, data=shape.model_dump(mode="json"))


def msg(message: ConversationMessage) -> SessionEntry:
    return entry(MESSAGE, MessageEntry(message=message))


def custom(id: str, custom_type: str, content: str) -> SessionEntry:
    return entry(CUSTOM_MESSAGE, CustomMessageEntry(id=id, custom_type=custom_type, content=content))


START = entry(SESSION, SessionStart(started=datetime(2026, 12, 14, 10, tzinfo=UTC)))
OTHER = SessionEntry(type="bookmark", data={"label": "someone else's"})
"""An entry of a type agent-session doesn't know."""


def session(*messages: ConversationMessage) -> list[SessionEntry]:
    return [START, *(msg(message) for message in messages)]


@dataclass
class ScriptedModel:
    turns: list[list[StreamEvent]]
    seen: list[list[ConversationMessage]] = field(default_factory=list)
    system_messages: list[str | None] = field(default_factory=list)

    async def __call__(
        self,
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition] = (),
    ) -> AsyncGenerator[StreamEvent]:
        self.seen.append(list(messages))
        self.system_messages.append(system_message)
        for event in self.turns[len(self.seen) - 1]:
            yield event


class AddTool:
    definition = ToolDefinition(name="add", parameters={"type": "object"})

    async def __call__(self, context: RunContext, arguments: dict[str, JsonValue] | str) -> ToolOutput:
        parsed: Any = json.loads(arguments) if isinstance(arguments, str) else arguments
        return ToolOutput(output=str(parsed["a"] + parsed["b"]))


class BrokenTool:
    definition = ToolDefinition(name="broken", parameters={"type": "object"})

    async def __call__(self, context: RunContext, arguments: dict[str, JsonValue] | str) -> ToolOutput:
        raise RuntimeError("the tool broke")


def tools(*given: ExtensionTool) -> Extension:
    """An extension that registers these tools."""

    async def tools(context: ExtensionContext) -> None:
        for tool in given:
            context.register_tool(tool)

    return tools


def handler(hook: str, decide: Callable[[Payload], Decision | None], name: str = "handler") -> Extension:
    """An extension that registers one handler on `hook`, deciding with `decide`."""

    async def handle(context: HookContext, payload: Payload) -> Decision | None:
        return decide(payload)

    async def extension(context: ExtensionContext) -> None:
        context.on(hook, handle)

    extension.__name__ = name
    return extension


def messages(store: MemoryStore) -> list[ConversationMessage]:
    return [MessageEntry.model_validate(e.data).message for e in store.kept if e.type == MESSAGE]


# --- a new session ----------------------------------------------------------------------------


async def test_a_new_session_starts_with_its_session_entry() -> None:
    store = MemoryStore()
    before = datetime.now(UTC)
    await agent_session(ScriptedModel([]), store)

    [kept] = store.kept
    assert kept.type == SESSION
    start = SessionStart.model_validate(kept.data)
    assert start.version == 1
    assert before <= start.started <= datetime.now(UTC)


async def test_each_message_is_recorded_as_it_is_added() -> None:
    store = MemoryStore()
    model = ScriptedModel([calls(("c1", "add", {"a": 5, "b": 6})), answer("11")])
    agent = await agent_session(model, store, [tools(AddTool())])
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
    prefix = handler("before_run", lambda payload: {"prompt": f"Answer briefly. {payload['prompt']}"})
    store = MemoryStore()
    agent = await agent_session(ScriptedModel([answer("11")]), store, [prefix])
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
    agent = await agent_session(first, store, [tools(AddTool())])
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    second = ScriptedModel([answer("21")])
    agent = await agent_session(second, store, [tools(AddTool())])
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

    agent = await agent_session(model, store, [tools(AddTool(), BrokenTool())], listeners=[listener])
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
        ([msg(user("Hi"))], "must start with its session entry"),
        ([OTHER, START, msg(user("Hi"))], "must start with its session entry"),
        ([START, START], "entries[1]: a second session entry"),
        (
            [START, SessionEntry(type=MESSAGE, data={"message": {"role": "robot", "content": "beep"}})],
            "entries[1]: a message entry's data doesn't fit: message:",
        ),
        ([START, SessionEntry(type=CUSTOM_MESSAGE, data={"id": "m1"})], "entries[1]: a custom_message entry's data doesn't fit: custom_type: Field required"),
        ([SessionEntry(type=SESSION, data={"started": "later"})], "entries[0]: a session entry's data doesn't fit: started:"),
        ([START, msg(result("c1", "1"))], "entries[1]: a tool message that answers no tool call"),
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


# --- extensions -------------------------------------------------------------------------------


async def test_extensions_register_tools_the_model_is_offered_in_order() -> None:
    model = ScriptedModel([answer("Hello.")])
    seen_tools: list[list[str]] = []
    original = model.__call__

    async def call(**kwargs: Any) -> AsyncGenerator[StreamEvent]:
        seen_tools.append([tool.name for tool in kwargs["tools"]])
        async for event in original(**kwargs):
            yield event

    agent = await agent_session(call, MemoryStore(), [tools(AddTool()), tools(BrokenTool())])
    await agent.prompt("Hi")
    await agent.wait_for_idle()

    assert seen_tools == [["add", "broken"]]


async def test_handlers_run_in_registration_order_and_the_first_decision_wins() -> None:
    calls: list[str] = []

    def decide(name: str, prompt: str | None) -> Callable[[Payload], Decision | None]:
        def decision(payload: Payload) -> Decision | None:
            calls.append(name)
            return None if prompt is None else {"prompt": prompt}

        return decision

    model = ScriptedModel([answer("11")])
    agent = await agent_session(
        model,
        MemoryStore(),
        [
            handler("before_run", decide("first", None)),
            handler("before_run", decide("second", "Second.")),
            handler("before_run", decide("third", "Third.")),
        ],
    )
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    assert calls == ["first", "second"]
    assert model.seen == [[user("Second.")]]


async def test_handlers_reach_the_loops_hook_points() -> None:
    def block(payload: Payload) -> Decision | None:
        return {"block": True, "reason": "not today"}

    def label(payload: Payload) -> Decision | None:
        return {"output": f"result: {payload['output']}"}

    store = MemoryStore()
    model = ScriptedModel([calls(("c1", "add", {"a": 5, "b": 6})), answer("11")])
    agent = await agent_session(model, store, [tools(AddTool()), handler("tool_result", label)])
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()
    assert result("c1", "result: 11") in messages(store)

    store = MemoryStore()
    model = ScriptedModel([calls(("c2", "add", {"a": 1, "b": 2})), answer("No.")])
    agent = await agent_session(model, store, [tools(AddTool()), handler("before_tool_call", block)])
    await agent.prompt("What is 1 + 2?")
    await agent.wait_for_idle()
    assert ToolMessage(role="tool", tool_call_id="c2", content="not today", is_error=True) in messages(store)


async def test_each_registration_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        await agent_session(ScriptedModel([]), MemoryStore(), [tools(AddTool()), handler("before_run", lambda p: None, "prefix")])

    assert [record.getMessage() for record in caplog.records] == [
        "extensions[0] (tools) registered tool add",
        "extensions[1] (prefix) registered a before_run handler",
    ]


async def test_registering_after_setup_is_refused() -> None:
    kept: list[ExtensionContext] = []

    async def keeper(context: ExtensionContext) -> None:
        kept.append(context)

    await agent_session(ScriptedModel([]), MemoryStore(), [keeper])

    with pytest.raises(AgentSessionError, match=r"extensions\[0\] \(keeper\): extensions can only register while the session is being set up"):
        kept[0].register_tool(AddTool())
    with pytest.raises(AgentSessionError, match="only register while"):
        kept[0].on("before_run", lambda payload: None)  # type: ignore[arg-type]  # refused before it is looked at


async def test_extensions_are_set_up_before_the_store_is_touched() -> None:
    store = MemoryStore()
    with pytest.raises(AgentSessionError):
        await agent_session(ScriptedModel([]), store, [tools(AddTool()), tools(AddTool())])
    assert store.kept == []


@pytest.mark.parametrize(
    ("extensions", "problem"),
    [
        (
            [tools(AddTool()), tools(AddTool())],
            "extensions[1] (tools): a tool named 'add' is already registered by extensions[0] (tools)",
        ),
        (
            [handler("after_run", lambda payload: None)],
            "extensions[0] (handler): no hook point named 'after_run'; the session emits before_run, "
            "before_tool_call and tool_result",
        ),
        ([tools("not a tool")], "extensions[0] (tools): a tool must be callable and have a definition, not str"),  # type: ignore[arg-type]  # deliberately not a tool
        (["not an extension"], "extensions[0]: an extension must be callable, not str"),
        ([lambda context: None], "extensions[0] (<lambda>): an extension must be async; calling it returned NoneType"),
    ],
)
async def test_extensions_a_session_cant_be_set_up_with(extensions: list[Any], problem: str) -> None:
    with pytest.raises(AgentSessionError) as raised:
        await agent_session(ScriptedModel([]), MemoryStore(), extensions)
    assert str(raised.value) == problem


async def test_an_extension_that_raises_is_named() -> None:
    async def broken(context: ExtensionContext) -> None:
        raise RuntimeError("this extension is broken")

    with pytest.raises(AgentSessionError, match=r"^extensions\[1\] \(broken\) failed: RuntimeError: this extension is broken$"):
        await agent_session(ScriptedModel([]), MemoryStore(), [tools(AddTool()), broken])


# --- commands ---------------------------------------------------------------------------------


def commands(**handlers: CommandHandler) -> Extension:
    """An extension that registers these commands, by name, in order."""

    async def commands(api: ExtensionContext) -> None:
        for name, handler in handlers.items():
            api.register_command(name, handler)

    return commands


async def trigger_intro(context: ExtensionCommandContext, name: str) -> None:
    await context.agent.prompt(f"Introduce yourself as {name}")
    await context.agent.wait_for_idle()


async def add(context: ExtensionCommandContext, a: int, b: int = 0) -> int:
    return a + b


async def test_a_command_drives_the_agent_through_its_context() -> None:
    store = MemoryStore()
    model = ScriptedModel([answer("Hello, I'm Otter.")])
    agent = await agent_session(model, store, [commands(trigger_intro=trigger_intro)])

    assert await agent.command("trigger_intro", "Otter") is None
    assert agent.is_idle()
    assert messages(store) == [user("Introduce yourself as Otter"), reply("Hello, I'm Otter.")]


async def test_a_command_takes_arguments_by_position_or_by_name_and_returns_its_result() -> None:
    agent = await agent_session(ScriptedModel([]), MemoryStore(), [commands(add=add)])

    assert await agent.command("add", 5, 6) == 11
    assert await agent.command("add", a=10, b=11) == 21
    assert await agent.command("add", 4, b=3) == 7
    assert await agent.command("add", 1) == 1


async def test_the_command_name_never_collides_with_a_handlers_arguments() -> None:
    async def echo(context: ExtensionCommandContext, command: str, name: str) -> str:
        return f"{command} {name}"

    agent = await agent_session(ScriptedModel([]), MemoryStore(), [commands(echo=echo)])
    assert await agent.command("echo", command="run", name="Otter") == "run Otter"


async def test_a_command_called_while_a_prompt_runs_queues_its_prompt_behind_it() -> None:
    store = MemoryStore()
    model = ScriptedModel([answer("11"), answer("Hello, I'm Otter.")])
    agent = await agent_session(model, store, [commands(trigger_intro=trigger_intro)])

    await agent.prompt("What is 5 + 6?")
    await agent.command("trigger_intro", "Otter")

    assert messages(store) == [
        user("What is 5 + 6?"), reply("11"), user("Introduce yourself as Otter"), reply("Hello, I'm Otter."),
    ]


async def test_commands_are_listed_in_registration_order() -> None:
    agent = await agent_session(
        ScriptedModel([]), MemoryStore(), [commands(trigger_intro=trigger_intro), commands(add=add)]
    )
    assert agent.commands() == ["trigger_intro", "add"]


async def test_a_handlers_own_error_reaches_the_caller_unchanged() -> None:
    async def fail(context: ExtensionCommandContext) -> None:
        raise RuntimeError("the command failed")

    agent = await agent_session(ScriptedModel([]), MemoryStore(), [commands(fail=fail)])
    with pytest.raises(RuntimeError, match="^the command failed$"):
        await agent.command("fail")
    with pytest.raises(RuntimeError):  # the session carries on: the command can be called again
        await agent.command("fail")


async def test_each_command_registration_and_call_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        agent = await agent_session(ScriptedModel([]), MemoryStore(), [commands(add=add)])
        await agent.command("add", 5, b=6)

    assert [record.getMessage() for record in caplog.records] == [
        "extensions[0] (commands) registered command add",
        "running command add(5, b=6) from extensions[0] (commands)",
    ]


@pytest.mark.parametrize(
    ("call", "problem"),
    [
        (("introduce", "Otter"), "no command named 'introduce'; the session has trigger_intro and add"),
        (
            ("trigger_intro", "Otter", "extra"),
            "command trigger_intro('Otter', 'extra') doesn't fit trigger_intro(name: str) from "
            "extensions[0] (commands): too many positional arguments",
        ),
        (
            ("trigger_intro",),
            "command trigger_intro() doesn't fit trigger_intro(name: str) from extensions[0] (commands): "
            "missing a required argument: 'name'",
        ),
    ],
)
async def test_calls_refused_before_the_handler_runs(call: tuple[str, ...], problem: str) -> None:
    model = ScriptedModel([])
    agent = await agent_session(model, MemoryStore(), [commands(trigger_intro=trigger_intro, add=add)])
    with pytest.raises(AgentSessionError) as raised:
        await agent.command(*call)
    assert str(raised.value) == problem
    assert model.seen == []


async def test_a_name_the_handler_doesnt_take_is_refused() -> None:
    agent = await agent_session(ScriptedModel([]), MemoryStore(), [commands(trigger_intro=trigger_intro)])
    with pytest.raises(AgentSessionError) as raised:
        await agent.command("trigger_intro", title="Captain")
    assert str(raised.value) == (
        "command trigger_intro(title='Captain') doesn't fit trigger_intro(name: str) from extensions[0] (commands): "
        "got an unexpected keyword argument 'title'"
    )


def switches_to(model: Any) -> CommandHandler:
    """A model command: switches the session to `model`."""

    async def switch(context: ExtensionCommandContext) -> None:
        await context.agent.set_model(model)

    return switch


async def test_a_command_switches_the_model_from_the_next_run(caplog: pytest.LogCaptureFixture) -> None:
    store = MemoryStore()
    first, second = ScriptedModel([answer("From A.")]), ScriptedModel([answer("From B.")])
    events: list[BaseModel] = []

    async def listener(event: BaseModel) -> None:
        events.append(event)

    agent = await agent_session(first, store, [commands(model=switches_to(second))], listeners=[listener])

    await agent.prompt("Hello?")
    await agent.wait_for_idle()
    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        await agent.command("model")
    await agent.prompt("And now?")
    await agent.wait_for_idle()

    assert first.seen == [[user("Hello?")]]
    assert second.seen == [[user("Hello?"), reply("From A."), user("And now?")]]  # the whole conversation
    assert events.count(ModelChanged()) == 1
    assert [record.getMessage() for record in caplog.records] == [
        "running command model() from extensions[0] (commands)",
        "extensions[0] (commands) set the model from the model command",
    ]
    assert [entry.type for entry in store.kept] == [SESSION, MESSAGE, MESSAGE, MESSAGE, MESSAGE]  # the switch isn't stored
    assert not hasattr(agent, "set_model")  # only a command's agent can switch


async def test_a_command_s_model_that_isn_t_a_model_is_refused_and_the_old_one_kept() -> None:
    model = ScriptedModel([answer("Still A.")])
    events: list[BaseModel] = []

    async def listener(event: BaseModel) -> None:
        events.append(event)

    agent = await agent_session(model, MemoryStore(), [commands(model=switches_to("not a model"))], listeners=[listener])

    with pytest.raises(AgentCoreError, match="the model must be callable, not str"):
        await agent.command("model")
    await agent.prompt("Hello?")
    await agent.wait_for_idle()

    assert len(model.seen) == 1
    assert ModelChanged() not in events


async def test_a_session_without_commands_says_so() -> None:
    agent = await agent_session(ScriptedModel([]), MemoryStore())
    with pytest.raises(AgentSessionError, match="^no command named 'help'; the session has no commands$"):
        await agent.command("help")


async def test_a_handler_that_isnt_async_is_refused_when_called() -> None:
    def sync(context: ExtensionCommandContext) -> int:
        return 1

    agent = await agent_session(ScriptedModel([]), MemoryStore(), [commands(sync=sync)])  # type: ignore[arg-type]  # deliberately not async
    with pytest.raises(AgentSessionError, match=r"^command 'sync' from extensions\[0\] \(commands\): its handler must be async; calling it returned int$"):
        await agent.command("sync")


@pytest.mark.parametrize(
    ("name", "handler", "problem"),
    [
        ("trigger intro", trigger_intro, "a command name must be a word without spaces, not 'trigger intro'"),
        ("", trigger_intro, "a command name must be a word without spaces, not ''"),
        ("go", "not a handler", "command 'go': its handler must be callable, not str"),
        ("go", lambda: None, "command 'go': its handler must take the command context as its first argument"),
    ],
)
async def test_commands_a_session_cant_be_set_up_with(name: str, handler: Any, problem: str) -> None:
    async def register(api: ExtensionContext) -> None:
        api.register_command(name, handler)

    with pytest.raises(AgentSessionError) as raised:
        await agent_session(ScriptedModel([]), MemoryStore(), [register])
    assert str(raised.value) == f"extensions[0] (register): {problem}"


async def test_a_command_name_can_be_registered_once() -> None:
    with pytest.raises(AgentSessionError) as raised:
        await agent_session(
            ScriptedModel([]), MemoryStore(), [commands(add=add), commands(add=add)]
        )
    assert str(raised.value) == "extensions[1] (commands): a command named 'add' is already registered by extensions[0] (commands)"


async def test_registering_a_command_after_setup_is_refused() -> None:
    kept: list[ExtensionContext] = []

    async def keeper(api: ExtensionContext) -> None:
        kept.append(api)

    await agent_session(ScriptedModel([]), MemoryStore(), [keeper])
    with pytest.raises(AgentSessionError, match="only register while the session is being set up"):
        kept[0].register_command("add", add)


# --- additions to the system message ----------------------------------------------------------


def appends(*texts: str) -> Extension:
    """An extension that appends these texts to the system message, in order."""

    async def appends(api: ExtensionContext) -> None:
        for text in texts:
            api.append_system_message(text)

    return appends


async def test_additions_follow_the_sessions_system_message_in_registration_order() -> None:
    model = ScriptedModel([answer("11")])
    agent = await agent_session(
        model,
        MemoryStore(),
        [appends("Always answer in French.", "Keep it short."), tools(AddTool()), appends("Sign off as Otter.")],
        system_message="Answer briefly.",
    )
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    assert model.system_messages == [
        "Answer briefly.\n\nAlways answer in French.\n\nKeep it short.\n\nSign off as Otter."
    ]


async def test_without_a_system_message_the_additions_are_the_whole_of_it() -> None:
    model = ScriptedModel([answer("11")])
    agent = await agent_session(model, MemoryStore(), [appends("Always answer in French.")])
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    assert model.system_messages == ["Always answer in French."]


async def test_without_either_the_system_message_is_sent_empty() -> None:
    model = ScriptedModel([answer("11")])
    agent = await agent_session(model, MemoryStore())
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    assert model.system_messages == [""]


async def test_a_system_message_of_none_sends_none() -> None:
    model = ScriptedModel([answer("11")])
    agent = await agent_session(model, MemoryStore(), system_message=None)
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    assert model.system_messages == [None]


async def test_every_model_call_of_every_run_gets_the_same_system_message() -> None:
    model = ScriptedModel([calls(("c1", "add", {"a": 5, "b": 6})), answer("11"), answer("21")])
    store = MemoryStore()
    agent = await agent_session(model, store, [appends("Always answer in French."), tools(AddTool())])
    await agent.prompt("What is 5 + 6?")
    await agent.prompt("Now add 10.")
    await agent.wait_for_idle()

    assert model.system_messages == ["Always answer in French."] * 3
    assert all(entry.type == "message" for entry in store.kept[1:])  # nothing but messages is stored


async def test_a_rebuilt_session_gets_the_additions_of_the_extensions_it_is_built_with() -> None:
    store = MemoryStore()
    first = await agent_session(ScriptedModel([answer("11")]), store, [appends("Always answer in French.")])
    await first.prompt("What is 5 + 6?")
    await first.wait_for_idle()

    model = ScriptedModel([answer("21")])
    again = await agent_session(model, store, [appends("Answer in German.")])
    await again.prompt("Now add 10.")
    await again.wait_for_idle()

    assert model.system_messages == ["Answer in German."]


async def test_each_addition_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        await agent_session(ScriptedModel([]), MemoryStore(), [appends("One.", "Two.")])

    assert [record.getMessage() for record in caplog.records] == [
        "extensions[0] (appends) appended to the system message",
        "extensions[0] (appends) appended to the system message",
    ]


@pytest.mark.parametrize("text", ["", "  \n"])
async def test_an_empty_addition_adds_nothing(text: str, caplog: pytest.LogCaptureFixture) -> None:
    model = ScriptedModel([answer("11")])
    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        agent = await agent_session(
            model, MemoryStore(), [appends("Always answer in French."), appends(text)], system_message="Answer briefly."
        )
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    assert model.system_messages == ["Answer briefly.\n\nAlways answer in French."]
    assert caplog.records[-1].getMessage() == (
        "extensions[1] (appends) appended nothing to the system message: the text was empty"
    )


@pytest.mark.parametrize("given", ["", None])
async def test_only_empty_additions_leave_the_system_message_as_given(given: str | None) -> None:
    model = ScriptedModel([answer("11")])
    agent = await agent_session(model, MemoryStore(), [appends("")], system_message=given)
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    assert model.system_messages == [given]


async def test_an_addition_that_isnt_text_is_refused() -> None:
    store = MemoryStore()
    with pytest.raises(AgentSessionError) as raised:
        await agent_session(ScriptedModel([]), store, [appends("Fine."), appends(7)])  # type: ignore[arg-type]  # deliberately not text
    assert str(raised.value) == "extensions[1] (appends): an addition to the system message must be text, not int"
    assert store.kept == []


async def test_appending_after_setup_is_refused() -> None:
    kept: list[ExtensionContext] = []

    async def keeper(api: ExtensionContext) -> None:
        kept.append(api)

    await agent_session(ScriptedModel([]), MemoryStore(), [keeper])
    with pytest.raises(AgentSessionError, match="only register while the session is being set up"):
        kept[0].append_system_message("Too late.")


@pytest.mark.parametrize("system_message", ["", "Answer briefly.", None])
async def test_without_additions_the_system_message_reaches_the_model_exactly_as_given(
    system_message: str | None,
) -> None:
    model = ScriptedModel([answer("11")])
    agent = await agent_session(model, MemoryStore(), system_message=system_message)
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    assert model.system_messages == [system_message]


async def test_additions_to_an_empty_system_message_stand_on_their_own() -> None:
    model = ScriptedModel([answer("11")])
    agent = await agent_session(model, MemoryStore(), [appends("Always answer in French.")], system_message="")
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    assert model.system_messages == ["Always answer in French."]


async def test_an_empty_system_message_with_only_empty_additions_stays_empty() -> None:
    model = ScriptedModel([answer("11")])
    agent = await agent_session(model, MemoryStore(), [appends("")], system_message="")
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    assert model.system_messages == [""]


# --- custom messages --------------------------------------------------------------------------


def formats(name: str = "formats", **formatters: Formatter) -> Extension:
    """An extension that registers these formatters, by type, in order, and keeps its context."""

    async def extension(api: ExtensionContext) -> None:
        for custom_type, formatter in formatters.items():
            api.register_formatter(custom_type, formatter)
        kept.append(api)

    kept: list[ExtensionContext] = []
    extension.__name__ = name
    extension.kept = kept  # type: ignore[attr-defined]  # the test reaches the context through it
    return extension


def context_of(extension: Extension) -> ExtensionContext:
    kept: list[ExtensionContext] = extension.kept  # type: ignore[attr-defined]  # set by formats()
    return kept[0]


def reminder(content: str) -> str:
    return f"Reminder: {content}"


def custom_entries(store: MemoryStore) -> list[CustomMessageEntry]:
    return [CustomMessageEntry.model_validate(e.data) for e in store.kept if e.type == CUSTOM_MESSAGE]


async def test_a_custom_message_is_stored_as_added_and_the_model_sees_it_formatted() -> None:
    store = MemoryStore()
    model = ScriptedModel([answer("Milk.")])
    events: list[BaseModel] = []

    async def listener(event: BaseModel) -> None:
        events.append(event)

    agent = await agent_session(model, store, [formats(reminder=reminder)], listeners=[listener])
    agent.add_custom_message("reminder", "buy milk")
    await agent.wait_for_idle()
    assert model.seen == []  # adding never calls the model

    await agent.prompt("What should I remember?")
    await agent.wait_for_idle()

    [entry] = custom_entries(store)
    assert (entry.custom_type, entry.content) == ("reminder", "buy milk")  # the content, not the formatted text
    assert events[0] == CustomMessageEvent(id=entry.id, custom_type="reminder", content="buy milk")
    assert model.seen == [[user("Reminder: buy milk"), user("What should I remember?")]]
    assert [e.type for e in store.kept] == ["session", "custom_message", "message", "message"]


async def test_the_host_and_command_handlers_can_add_custom_messages() -> None:
    model = ScriptedModel([answer("Both.")])

    async def remind(context: ExtensionCommandContext, text: str) -> None:
        context.agent.add_custom_message("reminder", text)

    agent = await agent_session(model, MemoryStore(), [formats(reminder=reminder), commands(remind=remind)])
    agent.add_custom_message("reminder", "buy milk")
    await agent.command("remind", "buy eggs")
    await agent.prompt("What should I remember?")
    await agent.wait_for_idle()

    assert model.seen == [[user("Reminder: buy milk"), user("Reminder: buy eggs"), user("What should I remember?")]]


async def test_any_extension_can_add_any_registered_type(caplog: pytest.LogCaptureFixture) -> None:
    async def remind(context: ExtensionCommandContext, text: str) -> None:
        context.agent.add_custom_message("reminder", text)

    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        agent = await agent_session(
            ScriptedModel([]), MemoryStore(), [formats("reminders", reminder=reminder), commands(remind=remind)]
        )
        await agent.command("remind", "buy milk")  # commands registers no type of its own
        agent.add_custom_message("reminder", "buy eggs")
        await agent.wait_for_idle()

    assert [record.getMessage() for record in caplog.records] == [
        "extensions[0] (reminders) registered a formatter for reminder",
        "extensions[1] (commands) registered command remind",
        "running command remind('buy milk') from extensions[1] (commands)",
        "extensions[1] (commands) added a reminder custom message from the remind command",
        "added a reminder custom message",  # the host's own
    ]


async def test_a_custom_message_added_mid_run_enters_once_the_run_is_over() -> None:
    model = ScriptedModel([calls(("c1", "add", {"a": 5, "b": 6})), answer("11."), answer("Noted.")])

    async def notes(api: ExtensionContext) -> None:
        api.register_formatter("reminder", reminder)

        async def note(context: HookContext, payload: Any) -> None:
            context.add_custom_message("reminder", f"the tool returned {payload['output']}")  # returns at once

        api.on("tool_result", note)

    agent = await agent_session(model, MemoryStore(), [tools(AddTool()), notes])
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()
    await agent.prompt("What did it return?")
    await agent.wait_for_idle()

    asked = [user("What is 5 + 6?"), calling(("c1", "add", {"a": 5, "b": 6})), result("c1", "11")]
    assert model.seen[1] == asked  # the rest of the run doesn't see it
    assert model.seen[2] == [*asked, reply("11."), user("Reminder: the tool returned 11"), user("What did it return?")]


async def test_a_formatter_may_return_text_parts_or_a_sequence_of_them() -> None:
    def everything(content: str) -> list[CustomUserText | CustomAssistantText | CustomToolCall]:
        return [
            CustomUserText(text=f"Load {content}."),
            CustomAssistantText(text="Loading."),
            CustomToolCall(name="skill", arguments={"name": content}, output="Run pdftotext."),
            CustomToolCall(name="skill", arguments={"name": "missing"}, output="no such skill", is_error=True),
        ]

    store = MemoryStore()
    model = ScriptedModel([answer("OK.")])
    agent = await agent_session(model, store, [formats(skill=everything)])
    agent.add_custom_message("skill", "pdf")
    await agent.prompt("Go")
    await agent.wait_for_idle()

    [entry] = custom_entries(store)
    first, second = f"custom-{entry.id}-0", f"custom-{entry.id}-1"
    assert model.seen == [[
        user("Load pdf."),
        AssistantMessage(role="assistant", content="Loading."),
        calling((first, "skill", {"name": "pdf"})),
        result(first, "Run pdftotext."),
        calling((second, "skill", {"name": "missing"})),
        ToolMessage(role="tool", tool_call_id=second, content="no such skill", is_error=True),
        user("Go"),
    ]]


@pytest.mark.parametrize(
    "output",
    ["", [], CustomUserText(text=""), [CustomAssistantText(text=""), CustomUserText(text="")]],
)
async def test_empty_output_keeps_the_custom_message_from_the_model(output: Any) -> None:
    store = MemoryStore()
    model = ScriptedModel([answer("OK.")])
    agent = await agent_session(model, store, [formats(ui_note=lambda content: output)])
    agent.add_custom_message("ui_note", "green")
    await agent.prompt("Hi")
    await agent.wait_for_idle()

    assert model.seen == [[user("Hi")]]
    assert [(e.custom_type, e.content) for e in custom_entries(store)] == [("ui_note", "green")]  # still kept


async def test_the_same_custom_message_twice_gets_tool_calls_with_different_ids() -> None:
    model = ScriptedModel([answer("OK.")])
    skill = lambda name: CustomToolCall(name="skill", arguments={"name": name}, output="Run pdftotext.")  # noqa: E731
    agent = await agent_session(model, MemoryStore(), [formats(skill=skill)])
    agent.add_custom_message("skill", "pdf")
    agent.add_custom_message("skill", "pdf")
    await agent.prompt("Go")
    await agent.wait_for_idle()

    [seen] = model.seen
    ids = [call.id for message in seen if isinstance(message, AssistantMessage) for call in message.tool_calls()]
    assert len(ids) == 2 and ids[0] != ids[1]


async def test_a_rebuilt_session_gets_the_same_messages_from_its_custom_messages() -> None:
    skill = lambda name: CustomToolCall(name="skill", arguments={"name": name}, output="Run pdftotext.")  # noqa: E731
    store = MemoryStore()
    first = ScriptedModel([answer("OK.")])
    agent = await agent_session(first, store, [formats(skill=skill)])
    agent.add_custom_message("skill", "pdf")
    await agent.prompt("Go")
    await agent.wait_for_idle()

    again = ScriptedModel([answer("Again.")])
    agent = await agent_session(again, store, [formats(skill=skill)])
    await agent.prompt("More")
    await agent.wait_for_idle()

    assert again.seen[0] == [*first.seen[0], reply("OK."), user("More")]  # ids and all: a prompt cache still matches


async def test_a_rebuild_formats_custom_messages_with_the_formatters_registered_now() -> None:
    store = MemoryStore([*session(), custom(id="m1", custom_type="reminder", content="buy milk")])
    model = ScriptedModel([answer("Milk.")])
    agent = await agent_session(model, store, [formats(reminder=lambda content: f"Remember: {content}")])
    await agent.prompt("What should I remember?")
    await agent.wait_for_idle()

    assert model.seen == [[user("Remember: buy milk"), user("What should I remember?")]]


def failing(content: str) -> str:
    raise KeyError(content)


@pytest.mark.parametrize(
    ("extensions", "warning"),
    [
        ([], "entries[1]: no formatter for custom message type 'reminder'; the model won't see it"),
        (
            [formats(reminder=failing)],
            "entries[1]: the formatter for custom message type 'reminder' raised KeyError: 'buy milk'; the model won't see it",
        ),
        (
            [formats(reminder=lambda content: 42)],  # type: ignore[arg-type]  # deliberately wrong
            "entries[1]: the formatter for custom message type 'reminder' returned an int; a formatter returns text, "
            "CustomUserText, CustomAssistantText, CustomToolCall or a sequence of them; the model won't see it",
        ),
    ],
)
async def test_a_custom_message_a_rebuild_cant_format_is_left_out_with_a_warning(
    extensions: list[Extension], warning: str, caplog: pytest.LogCaptureFixture
) -> None:
    store = MemoryStore(
        [START, custom(id="m1", custom_type="reminder", content="buy milk"), *session(user("Hello"), reply("Hello!"))[1:]]
    )
    model = ScriptedModel([answer("Milk.")])
    with caplog.at_level(logging.WARNING, logger="otter_agent_session.service"):
        agent = await agent_session(model, store, extensions)
    await agent.prompt("What should I remember?")
    await agent.wait_for_idle()

    assert [record.getMessage() for record in caplog.records] == [warning]
    assert model.seen == [[user("Hello"), reply("Hello!"), user("What should I remember?")]]
    assert len(custom_entries(store)) == 1  # the entry stays


def test_a_custom_message_ends_an_unfinished_turn_before_it() -> None:
    entries: list[SessionEntry] = [
        *session(user("Add"), calling(("c1", "add", {"a": 1, "b": 2}))),  # its run failed: no result
        custom(id="m1", custom_type="reminder", content="buy milk"),
    ]
    assert rebuild(entries, {"reminder": reminder}) == [user("Add"), user("Reminder: buy milk")]


async def test_the_extension_context_only_registers() -> None:
    async def early(api: ExtensionContext) -> None:
        api.register_formatter("greeting", lambda content: content)
        api.add_custom_message("greeting", "Hello")  # type: ignore[attr-defined]  # deliberately: it has none

    with pytest.raises(
        AgentSessionError,
        match=r"extensions\[0\] \(early\) failed: AttributeError: .* has no attribute 'add_custom_message'",
    ):
        await agent_session(ScriptedModel([]), MemoryStore(), [early])


@pytest.mark.parametrize(
    ("extensions", "add", "problem"),
    [
        ([formats(reminder=reminder)], ("todo", "x"), "no formatter for custom message type 'todo'; the session has reminder"),
        ([], ("todo", "x"), "no formatter for custom message type 'todo'; the session has no custom message types"),
        ([formats(reminder=reminder)], ("reminder", 42), "a custom message's content must be text, not int"),
        ([formats(reminder=failing)], ("reminder", "x"), "the formatter for custom message type 'reminder' raised KeyError: 'x'"),
        (
            [formats(raw=lambda content: ToolMessage(role="tool", tool_call_id="never", content=content))],  # type: ignore[arg-type]  # deliberately wrong
            ("raw", "x"),
            "the formatter for custom message type 'raw' returned a ToolMessage; a formatter returns text",
        ),
        (
            [formats(raw=lambda content: [CustomUserText(text="ok"), content])],  # deliberately wrong: a str inside the sequence
            ("raw", "x"),
            r"the formatter for custom message type 'raw' returned a sequence with a str at \[1\]",
        ),
    ],
)
async def test_adding_a_custom_message_that_cant_be_formatted_is_refused_and_nothing_is_queued(
    extensions: list[Extension], add: tuple[Any, Any], problem: str
) -> None:
    store = MemoryStore()
    agent = await agent_session(ScriptedModel([]), store, extensions)
    with pytest.raises(AgentSessionError, match=problem):
        agent.add_custom_message(*add)
    assert agent.is_idle()
    await agent.wait_for_idle()
    assert custom_entries(store) == []


@pytest.mark.parametrize(
    ("custom_type", "formatter", "problem"),
    [
        ("two words", reminder, "a custom message type must be a word without spaces, not 'two words'"),
        ("", reminder, "a custom message type must be a word without spaces, not ''"),
        ("reminder", "not callable", "the formatter for 'reminder' must be callable, not str"),
    ],
)
async def test_formatters_a_session_cant_be_set_up_with(custom_type: str, formatter: Any, problem: str) -> None:
    with pytest.raises(AgentSessionError, match=problem):
        await agent_session(ScriptedModel([]), MemoryStore(), [formats(**{custom_type: formatter})])


async def test_a_custom_message_type_gets_one_formatter() -> None:
    with pytest.raises(
        AgentSessionError,
        match=r"extensions\[1\] \(other\): a formatter for custom message type 'reminder' is already registered by "
        r"extensions\[0\] \(formats\)",
    ):
        await agent_session(ScriptedModel([]), MemoryStore(), [formats(reminder=reminder), formats("other", reminder=reminder)])


async def test_registering_a_formatter_after_setup_is_refused() -> None:
    extension = formats()
    await agent_session(ScriptedModel([]), MemoryStore(), [extension])
    with pytest.raises(AgentSessionError, match="only register while"):
        context_of(extension).register_formatter("late", reminder)


# --- the hook context -------------------------------------------------------------------------


def on_hooks(handle: Callable[[HookContext, Payload], Any], *hooks: str, name: str = "watch") -> Extension:
    """An extension that registers `handle` (returning no decision) on each of `hooks`."""

    async def handler(context: HookContext, payload: Payload) -> Decision | None:
        await handle(context, payload)
        return None

    async def extension(api: ExtensionContext) -> None:
        for hook in hooks:
            api.on(hook, handler)

    extension.__name__ = name
    return extension


async def test_a_handler_sees_its_hook_and_the_conversation_so_far() -> None:
    seen: list[tuple[str, list[ConversationMessage]]] = []

    async def watch(context: HookContext, payload: Payload) -> None:
        seen.append((context.hook, list(context.messages)))

    model = ScriptedModel([calls(("c1", "add", {"a": 5, "b": 6})), answer("11.")])
    agent = await agent_session(
        model, MemoryStore(), [tools(AddTool()), on_hooks(watch, "before_run", "before_tool_call", "tool_result")]
    )
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    asked = [user("What is 5 + 6?"), calling(("c1", "add", {"a": 5, "b": 6}))]
    assert seen == [("before_run", []), ("before_tool_call", asked), ("tool_result", asked)]


async def test_a_handler_can_abort_the_run(caplog: pytest.LogCaptureFixture) -> None:
    events: list[BaseModel] = []

    async def listener(event: BaseModel) -> None:
        events.append(event)

    async def stop(context: HookContext, payload: Payload) -> None:
        context.abort()

    model = ScriptedModel([calls(("c1", "add", {"a": 5, "b": 6}))])  # a second model call would fail
    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        agent = await agent_session(
            model, MemoryStore(), [tools(AddTool()), on_hooks(stop, "tool_result", name="stop")], listeners=[listener]
        )
        await agent.prompt("What is 5 + 6?")
        await agent.prompt("And again?")
        await agent.wait_for_idle()

    assert len(model.seen) == 1
    assert [type(event).__name__ for event in events[-2:]] == ["Done", "PromptsDropped"]
    assert "extensions[1] (stop) aborted the run from a tool_result handler" in caplog.messages


async def test_a_handler_can_queue_a_prompt_that_runs_after_the_run(caplog: pytest.LogCaptureFixture) -> None:
    async def follow_up(context: HookContext, payload: Payload) -> None:
        await context.prompt("Check it.")

    model = ScriptedModel([calls(("c1", "add", {"a": 5, "b": 6})), answer("11."), answer("Checked.")])
    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        agent = await agent_session(model, MemoryStore(), [tools(AddTool()), on_hooks(follow_up, "tool_result", name="checks")])
        await agent.prompt("What is 5 + 6?")
        await agent.wait_for_idle()

    assert model.seen[2][-2:] == [reply("11."), user("Check it.")]
    assert "extensions[1] (checks) queued a prompt from a tool_result handler" in caplog.messages


async def test_a_handler_can_add_a_custom_message_through_its_context(caplog: pytest.LogCaptureFixture) -> None:
    async def note(context: HookContext, payload: Payload) -> None:
        context.add_custom_message("reminder", f"the tool returned {payload['output']}")

    model = ScriptedModel([calls(("c1", "add", {"a": 5, "b": 6})), answer("11."), answer("Noted.")])
    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        agent = await agent_session(
            model, MemoryStore(), [tools(AddTool()), formats(reminder=reminder), on_hooks(note, "tool_result", name="notes")]
        )
        await agent.prompt("What is 5 + 6?")
        await agent.wait_for_idle()
        await agent.prompt("What did it return?")
        await agent.wait_for_idle()

    assert model.seen[2][-2:] == [user("Reminder: the tool returned 11"), user("What did it return?")]
    assert "extensions[2] (notes) added a reminder custom message from a tool_result handler" in caplog.messages


async def test_a_handler_that_takes_only_the_payload_is_refused() -> None:
    async def old(payload: Payload) -> None:
        return None

    async def extension(api: ExtensionContext) -> None:
        api.on("before_run", old)  # type: ignore[arg-type]  # deliberately the old shape

    with pytest.raises(
        AgentSessionError, match=r"extensions\[0\] \(extension\): a before_run handler must take the hook context and the payload"
    ):
        await agent_session(ScriptedModel([]), MemoryStore(), [extension])


# --- the run context tools are given ---------------------------------------------------------


class ContextTool:
    """A tool that hands its context to `act`, then returns what `act` returns."""

    def __init__(self, name: str, act: Callable[[RunContext], Any]) -> None:
        self.definition = ToolDefinition(name=name, parameters={"type": "object"})
        self._act = act

    async def __call__(self, context: RunContext, arguments: dict[str, JsonValue] | str) -> ToolOutput:
        return ToolOutput(output=str(await self._act(context)))


async def test_a_tool_sees_the_conversation_up_to_the_turn_calling_it() -> None:
    async def describe(context: RunContext) -> str:
        return ", ".join(message.role for message in context.messages)

    model = ScriptedModel([calls(("c1", "history", {})), answer("Seen.")])
    agent = await agent_session(model, MemoryStore(), [tools(ContextTool("history", describe))])
    await agent.prompt("What have you seen?")
    await agent.wait_for_idle()

    assert model.seen[1][-1] == result("c1", "user, assistant")


async def test_a_tool_can_abort_the_run(caplog: pytest.LogCaptureFixture) -> None:
    async def stop(context: RunContext) -> str:
        context.abort()
        return "stopping"

    events: list[BaseModel] = []

    async def listener(event: BaseModel) -> None:
        events.append(event)

    model = ScriptedModel([calls(("c1", "stop", {}))])  # a second model call would fail
    store = MemoryStore()
    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        agent = await agent_session(model, store, [tools(ContextTool("stop", stop))], listeners=[listener])
        await agent.prompt("Stop.")
        await agent.prompt("And then?")
        await agent.wait_for_idle()

    assert len(model.seen) == 1
    assert messages(store)[-1] == result("c1", "stopping")  # its result still goes in
    assert [type(event).__name__ for event in events[-2:]] == ["Done", "PromptsDropped"]
    assert "extensions[0] (tools) aborted the run from the stop tool" in caplog.messages


async def test_a_tool_can_queue_a_prompt_that_runs_after_the_run(caplog: pytest.LogCaptureFixture) -> None:
    async def schedule(context: RunContext) -> str:
        await context.prompt("Summarise.")
        return "scheduled"

    model = ScriptedModel([calls(("c1", "schedule", {})), answer("Scheduled."), answer("Summary.")])
    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        agent = await agent_session(model, MemoryStore(), [tools(ContextTool("schedule", schedule))])
        await agent.prompt("Schedule a summary.")
        await agent.wait_for_idle()

    assert model.seen[2][-2:] == [reply("Scheduled."), user("Summarise.")]
    assert "extensions[0] (tools) queued a prompt from the schedule tool" in caplog.messages


async def test_a_tool_can_add_a_custom_message(caplog: pytest.LogCaptureFixture) -> None:
    async def remember(context: RunContext) -> str:
        context.add_custom_message("reminder", "buy milk")
        return "noted"

    model = ScriptedModel([calls(("c1", "remember", {})), answer("Noted."), answer("Milk.")])
    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        agent = await agent_session(
            model, MemoryStore(), [formats(reminder=reminder), tools(ContextTool("remember", remember))]
        )
        await agent.prompt("Remember to buy milk.")
        await agent.wait_for_idle()
        await agent.prompt("What should I remember?")
        await agent.wait_for_idle()

    assert model.seen[2][-2:] == [user("Reminder: buy milk"), user("What should I remember?")]
    assert "extensions[1] (tools) added a reminder custom message from the remember tool" in caplog.messages


async def test_a_tool_that_takes_only_the_arguments_is_refused() -> None:
    class PlainTool:
        definition = ToolDefinition(name="plain", parameters={"type": "object"})

        async def __call__(self, arguments: dict[str, JsonValue] | str) -> ToolOutput:
            return ToolOutput(output="never")

    with pytest.raises(
        AgentSessionError, match=r"extensions\[0\] \(tools\): tool 'plain' must take the run context and the arguments"
    ):
        await agent_session(ScriptedModel([]), MemoryStore(), [tools(PlainTool())])  # type: ignore[arg-type]  # deliberately agent-loop's shape


# --- the read-only store every context offers ------------------------------------------------


def kinds(entries: Sequence[SessionEntry]) -> list[str]:
    """Each entry as `session`, its message's role, or `<type>: <content>` for a custom message."""
    def kind(e: SessionEntry) -> str:
        if e.type == MESSAGE:
            return MessageEntry.model_validate(e.data).message.role
        if e.type == CUSTOM_MESSAGE:
            found = CustomMessageEntry.model_validate(e.data)
            return f"{found.custom_type}: {found.content}"
        return e.type

    return [kind(e) for e in entries]


async def test_a_tool_reads_what_the_session_recorded_including_what_the_model_never_sees() -> None:
    async def read(context: RunContext) -> str:
        return ", ".join(kinds(await context.store.entries()))

    model = ScriptedModel([calls(("c1", "entries", {})), answer("Listed.")])
    agent = await agent_session(
        model, MemoryStore(), [formats(note=lambda content: ""), tools(ContextTool("entries", read))]
    )
    agent.add_custom_message("note", "green")
    await agent.prompt("What is recorded?")
    await agent.wait_for_idle()

    assert model.seen[0] == [user("What is recorded?")]  # the note is hidden from the model
    assert model.seen[1][-1] == result("c1", "session, note: green, user, assistant")


async def test_hook_handlers_and_commands_read_the_same_entries_as_the_host() -> None:
    seen: list[list[str]] = []

    async def before_run(context: HookContext, payload: Payload) -> None:
        seen.append(kinds(await context.store.entries()))

    async def read(context: ExtensionCommandContext) -> list[str]:
        return kinds(await context.agent.store.entries())

    store = MemoryStore()
    agent = await agent_session(
        ScriptedModel([answer("Hi."), answer("Again.")]),
        store,
        [on_hooks(before_run, "before_run"), commands(read=read)],
    )
    await agent.prompt("Hello")
    await agent.wait_for_idle()
    await agent.prompt("Again")
    await agent.wait_for_idle()

    assert seen == [["session"], ["session", "user", "assistant"]]  # the prompt being decided on isn't in yet
    assert await agent.command("read") == kinds(store.kept)
    assert kinds(await agent.store.entries()) == kinds(store.kept)


async def test_an_extension_reads_the_entries_at_setup_so_its_state_comes_back_on_resume() -> None:
    seen: list[list[str]] = []

    async def counts(api: ExtensionContext) -> None:
        entries = await api.store.entries()
        seen.append(kinds(entries))
        count = sum(
            e.type == CUSTOM_MESSAGE and CustomMessageEntry.model_validate(e.data).custom_type == "reminder"
            for e in entries
        )
        api.append_system_message(f"Reminders so far: {count}.")

    store = MemoryStore()
    model = ScriptedModel([answer("OK."), answer("Two.")])
    first = await agent_session(model, store, [formats(reminder=reminder), counts], system_message="Be brief.")
    first.add_custom_message("reminder", "buy milk")
    first.add_custom_message("reminder", "call mum")
    await first.prompt("Remember these.")
    await first.wait_for_idle()

    second = await agent_session(model, store, [formats(reminder=reminder), counts], system_message="Be brief.")
    await second.prompt("How many?")
    await second.wait_for_idle()

    assert seen == [["session"], ["session", "reminder: buy milk", "reminder: call mum", "user", "assistant"]]
    assert model.system_messages == ["Be brief.\n\nReminders so far: 0.", "Be brief.\n\nReminders so far: 2."]


async def test_setup_sees_a_new_sessions_start_which_is_written_once_setup_succeeds() -> None:
    seen: list[SessionEntry] = []
    store = MemoryStore()

    async def reads(api: ExtensionContext) -> None:
        seen.extend(await api.store.entries())
        assert store.kept == []  # not written yet

    await agent_session(ScriptedModel([]), store, [reads])

    assert seen == store.kept
    assert store.kept[0].type == SESSION


async def test_the_store_extensions_are_given_only_reads() -> None:
    async def appends(api: ExtensionContext) -> None:
        await api.store.append(SESSION, {"started": "2026-12-18T09:00:00Z"})  # type: ignore[attr-defined]  # deliberately: read-only

    store = MemoryStore()
    with pytest.raises(
        AgentSessionError, match=r"extensions\[0\] \(appends\) failed: AttributeError: .* has no attribute 'append'"
    ):
        await agent_session(ScriptedModel([]), store, [appends])
    assert store.kept == []


# --- extension points: what extensions provide each other --------------------------------------


NAMES: Key[list[str]] = Key("names")


def provides(value: list[str], name: str = "provider") -> Extension:
    async def extension(api: ExtensionContext) -> None:
        api.provide(NAMES, value)

    extension.__name__ = name
    return extension


def adds(name: str, item: str) -> Extension:
    async def extension(api: ExtensionContext) -> None:
        api.get(NAMES).append(item)

    extension.__name__ = name
    return extension


async def test_extensions_build_on_what_an_earlier_one_provides(caplog: pytest.LogCaptureFixture) -> None:
    names: list[str] = []
    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        agent = await agent_session(ScriptedModel([]), MemoryStore(), [provides(names), adds("a", "x"), adds("b", "y")])

    assert names == ["x", "y"]
    assert agent.get(NAMES) is names
    assert caplog.messages == [
        "extensions[0] (provider) provided names",
        "extensions[1] (a) got names from extensions[0] (provider)",
        "extensions[2] (b) got names from extensions[0] (provider)",
    ]


@pytest.mark.parametrize(
    ("extensions", "message"),
    [
        ([adds("a", "x")], r"extensions\[0\] \(a\): nothing provides 'names'; nothing is provided"),
        ([adds("a", "x"), provides([])], r"extensions\[0\] \(a\): nothing provides 'names'; nothing is provided"),
        (
            [provides([]), provides([], "again")],
            r"extensions\[1\] \(again\): 'names' is already provided by extensions\[0\] \(provider\)",
        ),
    ],
    ids=["missing", "provider-after", "provided-twice"],
)
async def test_a_missing_or_repeated_extension_point_fails_the_build(extensions: list[Extension], message: str) -> None:
    store = MemoryStore()
    with pytest.raises(AgentSessionError, match=message):
        await agent_session(ScriptedModel([]), store, extensions)
    assert store.kept == []


async def test_a_missing_key_lists_what_is_provided() -> None:
    async def wants_other(api: ExtensionContext) -> None:
        api.get(Key[int]("other"))

    with pytest.raises(AgentSessionError, match=r"extensions\[1\] \(wants_other\): nothing provides 'other'; provided: names"):
        await agent_session(ScriptedModel([]), MemoryStore(), [provides([]), wants_other])


async def test_after_setup_runs_once_every_extension_is_set_up_in_the_order_registered() -> None:
    order: list[str] = []

    def fixing(name: str) -> Extension:
        async def extension(api: ExtensionContext) -> None:
            order.append(f"set up {name}")

            async def done() -> None:
                order.append(f"after {name}")

            api.after_setup(done)

        extension.__name__ = name
        return extension

    await agent_session(ScriptedModel([]), MemoryStore(), [fixing("a"), fixing("b")])
    assert order == ["set up a", "set up b", "after a", "after b"]


async def test_nothing_can_be_registered_after_setup() -> None:
    async def late(api: ExtensionContext) -> None:
        async def done() -> None:
            api.register_tool(AddTool())

        api.after_setup(done)

    with pytest.raises(
        AgentSessionError, match=r"extensions\[0\] \(late\): extensions can only register while the session is being set up"
    ):
        await agent_session(ScriptedModel([]), MemoryStore(), [late])


async def test_a_failing_or_sync_after_setup_callback_fails_the_build() -> None:
    async def fails(api: ExtensionContext) -> None:
        async def done() -> None:
            raise ValueError("nope")

        api.after_setup(done)

    async def sync(api: ExtensionContext) -> None:
        api.after_setup(lambda: None)  # type: ignore[arg-type,return-value]  # deliberately not async

    with pytest.raises(AgentSessionError, match=r"extensions\[0\] \(fails\): its after_setup callback failed: ValueError: nope"):
        await agent_session(ScriptedModel([]), MemoryStore(), [fails])
    with pytest.raises(AgentSessionError, match=r"extensions\[0\] \(sync\): an after_setup callback must be async"):
        await agent_session(ScriptedModel([]), MemoryStore(), [sync])


async def test_tools_and_commands_get_what_was_provided_at_runtime() -> None:
    async def read(context: RunContext) -> str:
        provided = context.get(NAMES)
        return ", ".join(provided)

    async def names(context: ExtensionCommandContext) -> list[str]:
        return context.agent.get(NAMES)

    model = ScriptedModel([calls(("c1", "names", {})), answer("Done.")])
    agent = await agent_session(
        model, MemoryStore(), [provides([]), adds("a", "x"), tools(ContextTool("names", read)), commands(names=names)]
    )
    await agent.prompt("Names?")
    await agent.wait_for_idle()

    assert model.seen[1][-1] == result("c1", "x")
    assert await agent.command("names") == ["x"]
    with pytest.raises(AgentSessionError, match=r"nothing provides 'other'; provided: names"):
        agent.get(Key[int]("other"))


# --- releasing what extensions acquire ----------------------------------------------------------


def acquires(log: list[str], name: str, *, enter: bool = False, fail: bool = False) -> Extension:
    """Acquires `name` at setup, released through on_close (or enter); records both in `log`."""

    @asynccontextmanager
    async def held() -> AsyncIterator[str]:
        log.append(f"open {name}")
        yield name
        log.append(f"close {name}")

    async def extension(api: ExtensionContext) -> None:
        if enter:
            assert await api.enter(held()) == name
            return
        log.append(f"open {name}")

        async def release() -> None:
            if fail:
                raise RuntimeError(f"can't close {name}")
            log.append(f"close {name}")

        api.on_close(release)

    extension.__name__ = name
    return extension


async def test_aclose_releases_in_reverse_order_and_only_once() -> None:
    log: list[str] = []
    agent = await agent_session(
        ScriptedModel([]), MemoryStore(), [acquires(log, "a"), acquires(log, "b", enter=True), acquires(log, "c")]
    )
    await agent.aclose()
    await agent.aclose()

    assert log == ["open a", "open b", "open c", "close c", "close b", "close a"]


async def test_aclose_stops_the_run_before_releasing() -> None:
    log: list[str] = []
    started = asyncio.Event()

    async def slow(context: RunContext) -> str:
        started.set()
        await asyncio.sleep(0.05)
        log.append("tool done")
        return "done"

    model = ScriptedModel([calls(("c1", "slow", {}))])  # a second model call would fail
    agent = await agent_session(model, MemoryStore(), [acquires(log, "a"), tools(ContextTool("slow", slow))])
    await agent.prompt("Go.")
    await agent.prompt("And then?")
    await started.wait()
    await agent.aclose()

    assert log == ["open a", "tool done", "close a"]
    assert len(model.seen) == 1


async def test_a_failed_release_doesnt_stop_the_others() -> None:
    log: list[str] = []
    agent = await agent_session(
        ScriptedModel([]), MemoryStore(), [acquires(log, "a"), acquires(log, "b", fail=True), acquires(log, "c")]
    )
    with pytest.raises(AgentSessionError, match=r"closing the session failed: extensions\[1\] \(b\): RuntimeError: can't close b"):
        await agent.aclose()
    assert log == ["open a", "open b", "open c", "close c", "close a"]


async def test_a_session_that_fails_to_build_releases_what_was_acquired() -> None:
    log: list[str] = []

    async def fails(api: ExtensionContext) -> None:
        raise RuntimeError("no")

    async def fails_after(api: ExtensionContext) -> None:
        async def check() -> None:
            raise RuntimeError("no")

        api.after_setup(check)

    for last in (fails, fails_after):
        log.clear()
        with pytest.raises(AgentSessionError):
            await agent_session(ScriptedModel([]), MemoryStore(), [acquires(log, "a"), acquires(log, "b", enter=True), last])
        assert log == ["open a", "open b", "close b", "close a"]

    log.clear()
    with pytest.raises(OtterError):  # agent-core refuses a model that isn't callable, after setup
        await agent_session(object(), MemoryStore(), [acquires(log, "a")])  # type: ignore[arg-type]  # deliberately wrong
    assert log == ["open a", "close a"]


async def test_a_closed_session_refuses_new_work() -> None:
    async def noop(context: ExtensionCommandContext) -> None:
        return None

    agent = await agent_session(ScriptedModel([]), MemoryStore(), [formats(reminder=reminder), commands(noop=noop)])
    await agent.aclose()

    for attempt in (agent.prompt("Hi"), agent.command("noop")):
        with pytest.raises(AgentSessionError, match="the session is closed"):
            await attempt
    with pytest.raises(AgentSessionError, match="the session is closed"):
        agent.add_custom_message("reminder", "x")


async def test_async_with_closes_the_session_even_when_the_block_raises() -> None:
    log: list[str] = []
    async with await agent_session(ScriptedModel([]), MemoryStore(), [acquires(log, "a")]):
        pass
    assert log == ["open a", "close a"]

    log.clear()
    with pytest.raises(ValueError, match="inside"):
        async with await agent_session(ScriptedModel([]), MemoryStore(), [acquires(log, "a")]):
            raise ValueError("inside")
    assert log == ["open a", "close a"]


async def test_an_unclosed_session_with_releases_warns_when_collected() -> None:
    log: list[str] = []
    agent = await agent_session(ScriptedModel([]), MemoryStore(), [acquires(log, "a"), acquires(log, "b")])
    with pytest.warns(ResourceWarning, match=r"without aclose\(\); never released: extensions\[0\] \(a\), extensions\[1\] \(b\)"):
        del agent
        gc.collect()
    assert log == ["open a", "open b"]  # garbage collection releases nothing


async def test_a_closed_session_or_one_with_nothing_to_release_doesnt_warn() -> None:
    import warnings

    closed = await agent_session(ScriptedModel([]), MemoryStore(), [acquires([], "a")])
    await closed.aclose()
    plain = await agent_session(ScriptedModel([]), MemoryStore(), [])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        del closed, plain
        gc.collect()


async def test_closing_and_each_release_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    log: list[str] = []
    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        agent = await agent_session(
            ScriptedModel([]), MemoryStore(), [acquires(log, "a"), acquires(log, "b", enter=True), acquires(log, "c", fail=True)]
        )
        with pytest.raises(AgentSessionError):
            await agent.aclose()

    assert [m for m in caplog.messages if "regist" not in m] == [
        "extensions[1] (b) entered a context to exit on close",
        "closing the session",
        "closing: extensions[2] (c): RuntimeError: can't close c",
        "released extensions[1] (b)",
        "released extensions[0] (a)",
    ]


async def test_a_call_to_a_tool_no_extension_registered_is_an_error_naming_the_tools() -> None:
    store = MemoryStore()
    model = ScriptedModel([calls(("c1", "mul", {"a": 2, "b": 3})), answer("Sorry.")])
    agent = await agent_session(model, store, [tools(AddTool())])
    await agent.prompt("What is 2 * 3?")
    await agent.wait_for_idle()

    error = ToolMessage(role="tool", tool_call_id="c1", content="unknown tool 'mul'; available tools: add", is_error=True)
    assert messages(store)[2] == error
    assert messages(store)[-1] == reply("Sorry.")  # the model got to answer after it


async def test_the_tool_timeout_applies_to_session_tools() -> None:
    async def slow(context: RunContext) -> str:
        await asyncio.sleep(5)
        return "late"

    store = MemoryStore()
    model = ScriptedModel([calls(("c1", "slow", {})), answer("Too slow.")])
    agent = await agent_session(
        model, store, [tools(ContextTool("slow", slow))], limits=Limits(tool_timeout=0.05)
    )
    await agent.prompt("Take your time.")
    await agent.wait_for_idle()

    error = ToolMessage(role="tool", tool_call_id="c1", content="the tool timed out after 0.05 seconds", is_error=True)
    assert messages(store)[2] == error


async def test_entries_of_other_types_are_skipped_wherever_they_are(caplog: pytest.LogCaptureFixture) -> None:
    entries = [
        START,
        OTHER,
        msg(user("What is 5 + 6?")),
        msg(calling(("c1", "add", {"a": 5, "b": 6}))),
        SessionEntry(type="tool_audit", data=None),  # inside a turn: it doesn't break it up
        msg(result("c1", "11")),
        OTHER,
        msg(reply("11.")),
        OTHER,
    ]
    with caplog.at_level(logging.DEBUG, logger="otter_agent_session.service"):
        conversation = rebuild(entries)

    assert conversation == [user("What is 5 + 6?"), calling(("c1", "add", {"a": 5, "b": 6})), result("c1", "11"), reply("11.")]
    assert [m for m in caplog.messages if "skipped" in m] == [
        "entries[1]: skipped an entry of type 'bookmark'",
        "entries[4]: skipped an entry of type 'tool_audit'",
        "entries[6]: skipped an entry of type 'bookmark'",
        "entries[8]: skipped an entry of type 'bookmark'",
    ]


async def test_a_resumed_session_keeps_other_entries_and_appends_after_them() -> None:
    store = MemoryStore([*session(user("Hi"), reply("Hello!")), OTHER])
    model = ScriptedModel([answer("Bye.")])
    agent = await agent_session(model, store)
    await agent.prompt("Bye")
    await agent.wait_for_idle()

    assert model.seen == [[user("Hi"), reply("Hello!"), user("Bye")]]
    assert [e.type for e in store.kept] == ["session", "message", "message", "bookmark", "message", "message"]
    assert store.kept[3] == OTHER


# --- Extensions' own entries, and the starting model --------------------------------------------


class NoteTool:
    definition = ToolDefinition(name="note", parameters={"type": "object"})

    async def __call__(self, context: RunContext, arguments: dict[str, JsonValue] | str) -> ToolOutput:
        assert isinstance(arguments, dict)
        await context.append_entry("note", {"text": arguments["text"]})
        return ToolOutput(output="noted")


def writer(name: str = "writes") -> Extension:
    """An extension with a `write TYPE DATA` command that appends whatever it is given."""

    async def write(context: ExtensionCommandContext, type: str, data: Any = None) -> None:
        await context.append_entry(type, data)

    async def extension(api: ExtensionContext) -> None:
        api.register_command("write", write)

    extension.__name__ = name
    return extension


async def test_tools_hook_handlers_and_commands_append_their_own_entries(caplog: pytest.LogCaptureFixture) -> None:
    store = MemoryStore()
    model = ScriptedModel([calls(("c1", "note", {"text": "first"})), answer("Done.")])

    async def audit(context: HookContext, payload: Payload) -> None:
        await context.append_entry("audit", {"tool": payload["name"]})

    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        agent = await agent_session(
            model, store, [tools(NoteTool()), on_hooks(audit, "before_tool_call", name="audits"), writer()]
        )
        await agent.prompt("Take a note.")
        await agent.wait_for_idle()
        await agent.command("write", "bookmark", {"label": "after the note"})

    assert [(entry.type, entry.data) for entry in store.kept if entry.type not in (SESSION, MESSAGE)] == [
        ("audit", {"tool": "note"}),
        ("note", {"text": "first"}),
        ("bookmark", {"label": "after the note"}),
    ]
    assert [entry.type for entry in store.kept] == [
        SESSION, MESSAGE, MESSAGE, "audit", "note", MESSAGE, MESSAGE, "bookmark"  # fmt: skip
    ]
    assert model.seen[1] == [user("Take a note."), calling(("c1", "note", {"text": "first"})), result("c1", "noted")]
    appended = [record.getMessage() for record in caplog.records if "appended" in record.getMessage()]
    assert appended == [
        "extensions[1] (audits) appended an audit entry from a before_tool_call handler",
        "extensions[0] (tools) appended a note entry from the note tool",
        "extensions[2] (writes) appended a bookmark entry from the write command",
    ]


async def test_appends_reach_the_store_one_at_a_time_in_the_order_asked() -> None:
    class SlowStore(MemoryStore):
        async def append(self, type: str, data: JsonValue) -> None:
            if type == "slow":
                await asyncio.sleep(0.01)  # without ordering, "fast" would land first
            await super().append(type, data)

    store = SlowStore()

    async def both(context: ExtensionCommandContext) -> None:
        await asyncio.gather(context.append_entry("slow", 1), context.append_entry("fast", 2))

    agent = await agent_session(ScriptedModel([]), store, [commands(both=both)])
    await agent.command("both")

    assert [entry.type for entry in store.kept] == [SESSION, "slow", "fast"]


@pytest.mark.parametrize(
    ("type", "data", "problem"),
    [
        (
            "message",
            {"message": {"role": "user", "content": "Not from the user."}},
            "extensions[0] (writes) can't append a message entry from the write command: "
            "message entries are agent-session's own",
        ),
        (SESSION, {}, "can't append a session entry from the write command: session entries are agent-session's own"),
        (CUSTOM_MESSAGE, {}, "custom_message entries are agent-session's own"),
        ("", 1, "extensions[0] (writes) can't append an entry from the write command: its type is empty"),
        ("note", {"tags": {"a", "b"}}, "can't append a note entry from the write command: its data isn't JSON"),
    ],
)
async def test_entries_an_extension_cant_append(type: str, data: Any, problem: str) -> None:
    store = MemoryStore()
    agent = await agent_session(ScriptedModel([]), store, [writer()])
    with pytest.raises(AgentSessionError, match=re.escape(problem)):
        await agent.command("write", type, data)
    assert [entry.type for entry in store.kept] == [SESSION]  # nothing written


def starts_with(model: Any, name: str = "starts_with") -> Extension:
    """An extension that sets the session's starting model at setup."""

    async def extension(api: ExtensionContext) -> None:
        api.set_model(model)

    extension.__name__ = name
    return extension


async def test_an_extension_can_set_the_starting_model(caplog: pytest.LogCaptureFixture) -> None:
    host, chosen = ScriptedModel([]), ScriptedModel([answer("From B.")])
    events: list[BaseModel] = []

    async def listener(event: BaseModel) -> None:
        events.append(event)

    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        agent = await agent_session(host, MemoryStore(), [starts_with(chosen)], listeners=[listener])
    await agent.prompt("Hello?")
    await agent.wait_for_idle()

    assert host.seen == []
    assert chosen.seen == [[user("Hello?")]]
    assert ModelChanged() not in events  # set before agent-core is built
    assert [record.getMessage() for record in caplog.records] == ["extensions[0] (starts_with) set the starting model"]


async def test_only_one_extension_may_set_the_starting_model() -> None:
    store = MemoryStore()
    with pytest.raises(AgentSessionError) as raised:
        await agent_session(ScriptedModel([]), store, [starts_with(ScriptedModel([])), starts_with(ScriptedModel([]), "again")])
    assert str(raised.value) == (
        "extensions[1] (again) can't set the starting model: extensions[0] (starts_with) has set it"
    )
    assert store.kept == []  # a session that fails to build leaves its store as it was


async def test_the_starting_model_is_checked_and_only_set_during_setup() -> None:
    with pytest.raises(AgentSessionError, match=r"^extensions\[0\] \(starts_with\): the starting model must be callable, not str$"):
        await agent_session(ScriptedModel([]), MemoryStore(), [starts_with("not a model")])

    kept: list[ExtensionContext] = []

    async def keeps(api: ExtensionContext) -> None:
        kept.append(api)

    await agent_session(ScriptedModel([]), MemoryStore(), [keeps])
    with pytest.raises(AgentSessionError, match="can only register while the session is being set up"):
        kept[0].set_model(ScriptedModel([]))


# --- presets: with_extensions ----------------------------------------------------------------


def noting(name: str, order: list[str]) -> Extension:
    """An extension that notes its name in `order` when it is set up, and registers a command of it."""

    async def extension(api: ExtensionContext) -> None:
        order.append(name)

        async def command(context: ExtensionCommandContext) -> str:
            return name

        api.register_command(name, command)

    extension.__name__ = name
    return extension


async def test_a_preset_s_extensions_are_set_up_before_the_ones_given() -> None:
    order: list[str] = []
    preset = with_extensions(noting("a", order), noting("b", order))(agent_session)

    session = await preset(ScriptedModel([]), MemoryStore(), [noting("c", order)])
    assert order == ["a", "b", "c"]
    assert session.commands() == ["a", "b", "c"]

    order.clear()
    await preset(ScriptedModel([]), MemoryStore(), extensions=[noting("d", order)])  # by keyword too
    assert order == ["a", "b", "d"]

    order.clear()
    session = await preset(ScriptedModel([]), MemoryStore())  # none given: just the preset's
    assert order == ["a", "b"]
    assert await session.command("b") == "b"


async def test_stacked_presets_set_up_the_innermost_first() -> None:
    order: list[str] = []
    inner = with_extensions(noting("inner", order))(agent_session)
    outer = with_extensions(noting("outer", order))(inner)

    await outer(ScriptedModel([]), MemoryStore(), [noting("given", order)])
    assert order == ["inner", "outer", "given"]


async def test_a_preset_passes_on_every_other_argument_as_given() -> None:
    order: list[str] = []
    events: list[Any] = []

    async def listen(event: Any) -> None:
        events.append(event)

    model = ScriptedModel([answer("Hi.")])
    preset = with_extensions(noting("a", order))(agent_session)
    session = await preset(model, MemoryStore(), [], "Answer briefly.", Limits(max_turns=1), listeners=[listen])
    await session.prompt("Hello")
    await session.wait_for_idle()

    assert model.system_messages == ["Answer briefly."]
    assert "UserMessageEvent" in [type(event).__name__ for event in events]  # the listener was passed on


async def test_sessions_from_one_preset_share_its_extensions_but_not_their_state() -> None:
    def counter() -> Extension:
        async def counter(api: ExtensionContext) -> None:
            count = 0  # per session: inside the setup call

            async def bump(context: ExtensionCommandContext) -> int:
                nonlocal count
                count += 1
                return count

            api.register_command("bump", bump)

        return counter

    preset = with_extensions(counter())(agent_session)
    first = await preset(ScriptedModel([]), MemoryStore())
    second = await preset(ScriptedModel([]), MemoryStore())

    assert [await first.command("bump"), await first.command("bump")] == [1, 2]
    assert await second.command("bump") == 1


def test_a_preset_keeps_the_function_s_signature() -> None:
    preset = with_extensions(noting("a", []))(agent_session)
    assert inspect.signature(preset) == inspect.signature(agent_session)
    assert preset.__wrapped__ is agent_session  # type: ignore[attr-defined]
    assert preset.__doc__ == agent_session.__doc__


async def test_an_extension_the_preset_already_has_is_refused() -> None:
    order: list[str] = []
    preset = with_extensions(noting("a", order))(agent_session)
    with pytest.raises(AgentSessionError) as raised:
        await preset(ScriptedModel([]), MemoryStore(), [noting("a", order)])
    assert str(raised.value) == "extensions[1] (a): a command named 'a' is already registered by extensions[0] (a)"


async def test_what_with_extensions_refuses() -> None:
    with pytest.raises(
        AgentSessionError, match=r"^with_extensions: preset\[1\] must be an extension or an extension_factory, not str$"
    ):
        with_extensions(noting("a", []), "b")  # type: ignore[arg-type]  # the runtime guard

    def not_async(model: Any, store: Any, extensions: Any = ()) -> Any: ...

    with pytest.raises(AgentSessionError, match="^with_extensions wraps an async function like agent_session; not_async isn't one$"):
        with_extensions()(not_async)

    async def no_extensions(model: Any, store: Any) -> Any: ...

    with pytest.raises(
        AgentSessionError,
        match="^with_extensions wraps a function with an extensions parameter, like agent_session; no_extensions has none$",
    ):
        with_extensions()(no_extensions)

    preset = with_extensions(noting("a", []))(agent_session)
    with pytest.raises(AgentSessionError, match="^extensions must be a list of extensions, not str$"):
        await preset(ScriptedModel([]), MemoryStore(), "calculator")  # type: ignore[arg-type]  # the runtime guard


# --- presets: extension_factory --------------------------------------------------------------


class Counting:
    """An extension that keeps its count on itself: shared by sessions, the count carries over."""

    def __init__(self, command: str = "count") -> None:
        self.__name__ = command
        self.command = command
        self.count = 0

    async def __call__(self, api: ExtensionContext) -> None:
        async def count(context: ExtensionCommandContext) -> int:
            self.count += 1
            return self.count

        api.register_command(self.command, count)


async def test_an_extension_factory_is_called_for_each_session_in_preset_order() -> None:
    made: list[str] = []
    order: list[str] = []

    def counting(command: str = "count") -> Counting:
        made.append(command)
        return Counting(command)

    preset = with_extensions(noting("a", order), extension_factory(counting, command="b"))(agent_session)
    assert made == []  # nothing is made with the preset

    first = await preset(ScriptedModel([]), MemoryStore(), [noting("c", order)])
    second = await preset(ScriptedModel([]), MemoryStore())
    assert made == ["b", "b"]
    assert first.commands() == ["a", "b", "c"]
    assert [await first.command("b"), await first.command("b")] == [1, 2]
    assert await second.command("b") == 1  # its own


async def test_shared_an_extension_s_own_state_carries_over_between_sessions() -> None:
    preset = with_extensions(Counting())(agent_session)
    first = await preset(ScriptedModel([]), MemoryStore())
    second = await preset(ScriptedModel([]), MemoryStore())
    assert [await first.command("count"), await second.command("count")] == [1, 2]


async def test_stacked_factories_are_made_outermost_first_and_set_up_innermost_first() -> None:
    made: list[str] = []

    def counting(command: str) -> Counting:
        made.append(command)
        return Counting(command)

    inner = with_extensions(extension_factory(counting, "inner"))(agent_session)
    outer = with_extensions(extension_factory(counting, "outer"))(inner)
    session = await outer(ScriptedModel([]), MemoryStore())
    assert made == ["outer", "inner"]
    assert session.commands() == ["inner", "outer"]


def test_an_extension_factory_s_arguments_are_checked_when_it_is_made() -> None:
    def counting(command: str = "count") -> Counting:
        return Counting(command)

    with pytest.raises(
        AgentSessionError,
        match="^extension_factory: counting can't take these arguments: got an unexpected keyword argument 'colour'$",
    ):
        extension_factory(counting, colour="red")  # type: ignore[call-arg]  # the runtime check
    with pytest.raises(AgentSessionError, match="^extension_factory: counting can't take these arguments: too many positional arguments$"):
        extension_factory(counting, "a", "b")  # type: ignore[call-arg]  # the runtime check
    with pytest.raises(AgentSessionError, match="^extension_factory: the factory must be callable, not str$"):
        extension_factory("counting")  # type: ignore[arg-type]  # the runtime guard
    assert repr(extension_factory(counting)) == "extension_factory(counting)"


async def test_a_factory_that_fails_fails_the_build_naming_the_preset_item() -> None:
    def broken() -> Extension:
        raise RuntimeError("no settings")

    preset = with_extensions(noting("a", []), extension_factory(broken))(agent_session)
    with pytest.raises(AgentSessionError) as raised:
        await preset(ScriptedModel([]), MemoryStore())
    assert str(raised.value) == "preset[1] (broken): making the extension failed: RuntimeError: no settings"

    def not_an_extension() -> Any:
        return "calculator"

    preset = with_extensions(extension_factory(not_an_extension))(agent_session)
    with pytest.raises(AgentSessionError, match=r"^extensions\[0\]: an extension must be callable, not str$"):
        await preset(ScriptedModel([]), MemoryStore())

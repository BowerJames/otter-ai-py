import json
import logging
from collections.abc import AsyncGenerator, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import BaseModel, JsonValue

from otter_agent_core.events import RunFailed
from otter_agent_loop.interfaces import ConversationMessage, Tool, ToolDefinition, ToolOutput
from otter_agent_session.conversation import MessageEntry, SessionEntry, SessionStart
from otter_agent_session.interfaces import CommandHandler, Extension, ExtensionCommandContext, ExtensionContext
from otter_agent_session.service import AgentSessionError, agent_session, rebuild
from otter_hooks.interfaces import Decision, Payload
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

    async def __call__(self, arguments: dict[str, JsonValue] | str) -> ToolOutput:
        parsed: Any = json.loads(arguments) if isinstance(arguments, str) else arguments
        return ToolOutput(output=str(parsed["a"] + parsed["b"]))


class BrokenTool:
    definition = ToolDefinition(name="broken", parameters={"type": "object"})

    async def __call__(self, arguments: dict[str, JsonValue] | str) -> ToolOutput:
        raise RuntimeError("the tool broke")


def tools(*given: Tool) -> Extension:
    """An extension that registers these tools."""

    async def tools(context: ExtensionContext) -> None:
        for tool in given:
            context.register_tool(tool)

    return tools


def handler(hook: str, decide: Callable[[Payload], Decision | None], name: str = "handler") -> Extension:
    """An extension that registers one handler on `hook`, deciding with `decide`."""

    async def handle(payload: Payload) -> Decision | None:
        return decide(payload)

    async def extension(context: ExtensionContext) -> None:
        context.on(hook, handle)

    extension.__name__ = name
    return extension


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


async def test_without_either_there_is_no_system_message() -> None:
    model = ScriptedModel([answer("11")])
    agent = await agent_session(model, MemoryStore())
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


async def test_only_empty_additions_and_no_system_message_leave_none() -> None:
    model = ScriptedModel([answer("11")])
    agent = await agent_session(model, MemoryStore(), [appends("")])
    await agent.prompt("What is 5 + 6?")
    await agent.wait_for_idle()

    assert model.system_messages == [None]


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

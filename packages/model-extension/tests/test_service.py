import logging
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic import BaseModel, JsonValue

from otter_agent_core.events import ModelChanged
from otter_agent_loop.interfaces import ConversationMessage, Model, ToolDefinition
from otter_agent_session.conversation import MESSAGE, SESSION, MessageEntry, SessionStart
from otter_agent_session.interfaces import SessionEntry
from otter_agent_session.service import AgentSessionError, agent_session
from otter_model_catalog.service import catalog
from otter_model_extension.config import MODEL_CHANGE
from otter_model_extension.interfaces import ModelSource
from otter_model_extension.service import ModelExtensionError, model_extension
from otter_model_stream.conversation import AssistantMessage, TextBlock, UserMessage
from otter_model_stream.events import AssistantMessageEvent, StreamEvent


class MemoryStore:
    def __init__(self, entries: Sequence[SessionEntry] = ()) -> None:
        self.kept: list[SessionEntry] = list(entries)

    async def entries(self) -> list[SessionEntry]:
        return list(self.kept)

    async def append(self, type: str, data: JsonValue) -> None:
        self.kept.append(SessionEntry(type=type, data=data))


def said(text: str) -> AssistantMessage:
    return AssistantMessage(role="assistant", content=[TextBlock(type="text", text=text)])


def user(text: str) -> UserMessage:
    return UserMessage(role="user", content=text)


@dataclass
class ScriptedModel:
    """Answers each call with the next text, and keeps what each call was sent."""

    answers: list[str] = field(default_factory=list)
    seen: list[list[ConversationMessage]] = field(default_factory=list)

    async def __call__(
        self, *, system_message: str | None, messages: Sequence[ConversationMessage], tools: Sequence[ToolDefinition] = ()
    ) -> AsyncGenerator[StreamEvent]:
        self.seen.append(list(messages))
        yield AssistantMessageEvent(message=said(self.answers[len(self.seen) - 1]), reason="stop", provider_reason="end_turn")


class Source:
    """Models by "provider/model", keeping what was asked for."""

    def __init__(self, **models: ScriptedModel) -> None:
        self.models = models
        self.asked: list[tuple[str, str, str | None, str | None]] = []

    def model(self, provider: str, model: str, protocol: str | None = None, thinking: str | None = None) -> Model:
        self.asked.append((provider, model, protocol, thinking))
        try:
            return self.models[f"{provider}_{model}"]
        except KeyError:
            raise LookupError(f"no model {provider}/{model}") from None


def change(model: str, protocol: str | None = None, thinking: str | None = None) -> SessionEntry:
    return SessionEntry(type=MODEL_CHANGE, data={"provider": "zai", "model": model, "protocol": protocol, "thinking": thinking})


def started(*messages: UserMessage | AssistantMessage) -> list[SessionEntry]:
    return [
        SessionEntry(type=SESSION, data=SessionStart.model_validate({"started": "2026-12-19T09:00:00Z"}).model_dump(mode="json")),
        *(SessionEntry(type=MESSAGE, data=MessageEntry(message=message).model_dump(mode="json")) for message in messages),
    ]


def test_the_catalog_is_a_model_source() -> None:
    source: ModelSource = catalog()  # checked by mypy: the catalog has the shape the extension takes
    assert callable(source.model)


async def test_the_command_switches_the_model_and_keeps_the_switch(caplog: pytest.LogCaptureFixture) -> None:
    a, b = ScriptedModel(["From A."]), ScriptedModel(["From B."])
    source, store = Source(zai_a=a, zai_b=b), MemoryStore()
    events: list[BaseModel] = []

    async def listener(event: BaseModel) -> None:
        events.append(event)

    session = await agent_session(a, store, [model_extension(source)], listeners=[listener])
    await session.prompt("Hello?")
    await session.wait_for_idle()
    with caplog.at_level(logging.INFO, logger="otter_agent_session.service"):
        returned = await session.command("model", "zai", "b", "anthropic-messages", "low")
    await session.prompt("And now?")
    await session.wait_for_idle()

    switch = {"provider": "zai", "model": "b", "protocol": "anthropic-messages", "thinking": "low"}
    assert returned == switch
    assert source.asked == [("zai", "b", "anthropic-messages", "low")]
    assert b.seen == [[user("Hello?"), said("From A."), user("And now?")]]
    assert events.count(ModelChanged()) == 1
    assert [(entry.type, entry.data) for entry in store.kept if entry.type == MODEL_CHANGE] == [(MODEL_CHANGE, switch)]
    assert [entry.type for entry in store.kept] == [SESSION, MESSAGE, MESSAGE, MODEL_CHANGE, MESSAGE, MESSAGE]
    assert [record.getMessage() for record in caplog.records] == [
        "running command model('zai', 'b', 'anthropic-messages', 'low') from extensions[0] (model_extension)",
        "extensions[0] (model_extension) set the model from the model command",
        "extensions[0] (model_extension) appended a model_change entry from the model command",
    ]


async def test_the_command_without_arguments_says_which_model_the_session_is_on() -> None:
    a, b = ScriptedModel(), ScriptedModel()
    source = Source(zai_a=a, zai_b=b)
    session = await agent_session(a, MemoryStore(), [model_extension(source)])

    assert await session.command("model") is None  # the host's model, which it can't name
    await session.command("model", "zai", "b")
    assert await session.command("model") == {"provider": "zai", "model": "b", "protocol": None, "thinking": None}
    assert source.asked == [("zai", "b", None, None)]  # nothing built to answer


async def test_a_resumed_session_starts_on_its_last_switch() -> None:
    a, b, c = ScriptedModel(), ScriptedModel(), ScriptedModel(["From C."])
    source = Source(zai_a=a, zai_b=b, zai_c=c)
    store = MemoryStore([*started(user("Hello?"), said("From A.")), change("b", "anthropic-messages", "low"), change("c")])

    session = await agent_session(a, store, [model_extension(source)])
    await session.prompt("And now?")
    await session.wait_for_idle()

    assert source.asked == [("zai", "c", None, None)]  # only the last switch is built
    assert a.seen == b.seen == []
    assert c.seen == [[user("Hello?"), said("From A."), user("And now?")]]
    assert await session.command("model") == {"provider": "zai", "model": "c", "protocol": None, "thinking": None}


async def test_a_new_session_starts_on_the_host_s_model() -> None:
    a = ScriptedModel(["From A."])
    session = await agent_session(a, MemoryStore(), [model_extension(Source())])
    await session.prompt("Hello?")
    await session.wait_for_idle()
    assert a.seen == [[user("Hello?")]]


@pytest.mark.parametrize(
    ("entry", "problem"),
    [
        (
            change("gone"),
            "extensions[0] (model_extension) failed: ModelExtensionError: entries[3]: can't rebuild the model "
            "zai/gone: LookupError: no model zai/gone",
        ),
        (
            SessionEntry(type=MODEL_CHANGE, data={"provider": "zai"}),
            "extensions[0] (model_extension) failed: ModelExtensionError: entries[3]: a model_change entry's data "
            "doesn't fit: model: Field required",
        ),
    ],
)
async def test_a_stored_switch_that_cant_be_rebuilt_fails_the_build(entry: SessionEntry, problem: str) -> None:
    a = ScriptedModel()
    store = MemoryStore([*started(user("Hello?"), said("From A.")), entry])
    with pytest.raises(AgentSessionError) as raised:
        await agent_session(a, store, [model_extension(Source(zai_a=a))])
    assert str(raised.value) == problem
    assert len(store.kept) == 4  # nothing written


@pytest.mark.parametrize(
    ("args", "raised", "problem"),
    [
        (("zai",), ModelExtensionError, "the model command takes a provider and a model, or nothing"),
        (("zai", "b", "carrier-pigeon"), ModelExtensionError, "the model command's arguments don't fit: protocol: Input should be"),
        (("zai", "b", None, "lots"), ModelExtensionError, "the model command's arguments don't fit: thinking: Input should be"),
        (("zai", "nope"), LookupError, "no model zai/nope"),
    ],
)
async def test_a_switch_that_fails_changes_nothing(args: tuple[Any, ...], raised: type[Exception], problem: str) -> None:
    a, b = ScriptedModel(["From A."]), ScriptedModel()
    store = MemoryStore()
    session = await agent_session(a, store, [model_extension(Source(zai_a=a, zai_b=b))])
    with pytest.raises(raised, match=problem):
        await session.command("model", *args)
    await session.prompt("Hello?")
    await session.wait_for_idle()
    assert len(a.seen) == 1
    assert await session.command("model") is None
    assert all(entry.type != MODEL_CHANGE for entry in store.kept)

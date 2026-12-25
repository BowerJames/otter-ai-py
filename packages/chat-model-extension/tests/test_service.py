import logging
from collections.abc import AsyncGenerator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic import BaseModel, JsonValue, SecretStr

from otter_chat_catalog.interfaces import ThinkingLevel
from otter_chat_catalog.service import Catalog, CatalogError, catalog
from otter_chat_core.events import ModelChanged
from otter_chat_loop.interfaces import ConversationMessage
from otter_chat_model_extension.config import MODEL_CHANGE
from otter_chat_model_extension.service import (
    ChatModelExtensionError,
    api_key_variable,
    environment_api_keys,
    given_api_keys,
    chat_model_extension,
)
from otter_chat_session.conversation import MESSAGE, SESSION, MessageEntry, SessionStart
from otter_chat_session.interfaces import SessionEntry
from otter_chat_session.service import ChatSessionError, chat_session
from otter_chat_stream.conversation import AssistantMessage, TextBlock, UserMessage
from otter_chat_stream.events import AssistantMessageEvent, StreamEvent
from otter_chat_stream.service import Model as StreamModel
from otter_tools.config import Tool as ToolDefinition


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

    async def aclose(self) -> None:
        pass


class ScriptedProvider:
    """A provider whose models are scripted models, by id, keeping what it was asked to build. Like
    a provider package, it refuses a protocol it doesn't speak and a model it doesn't have."""

    def __init__(self, provider_id: str, **models: ScriptedModel) -> None:
        self.id = provider_id
        self.scripted = models
        self.asked: list[tuple[str, str, str, str | None]] = []

    def chat_models(self) -> list[Any]:
        return []

    def chat_model(
        self,
        model: str,
        *,
        protocol: str,
        api_key: SecretStr,
        thinking: ThinkingLevel | None = None,
        overrides: Mapping[str, JsonValue] = {},  # noqa: B006  # only read
    ) -> StreamModel:
        self.asked.append((self.id, model, protocol, thinking))
        if protocol not in ("chat-completions", "anthropic-messages"):
            raise ValueError(f"{self.id} speaks chat-completions or anthropic-messages, not {protocol!r}")
        try:
            return self.scripted[model]
        except KeyError:
            raise LookupError(f"no model {self.id}/{model}") from None


KEYS = given_api_keys({"zai": SecretStr("stand-in-key")})
"""The stand-in provider zai's key."""


def zai_extension(provider: ScriptedProvider) -> Any:
    """The extension over a catalog of just this stand-in provider, its key given."""
    return chat_model_extension(catalog([provider]), KEYS)


def change(model: str, protocol: str = "chat-completions", thinking: str | None = "low") -> SessionEntry:
    return SessionEntry(type=MODEL_CHANGE, data={"provider": "zai", "model": model, "protocol": protocol, "thinking": thinking})


def started(*messages: UserMessage | AssistantMessage) -> list[SessionEntry]:
    return [
        SessionEntry(type=SESSION, data=SessionStart.model_validate({"started": "2026-12-19T09:00:00Z"}).model_dump(mode="json")),
        *(SessionEntry(type=MESSAGE, data=MessageEntry(message=message).model_dump(mode="json")) for message in messages),
    ]


async def test_the_command_switches_the_model_and_keeps_the_switch(caplog: pytest.LogCaptureFixture) -> None:
    a, b = ScriptedModel(["From A."]), ScriptedModel(["From B."])
    source, store = ScriptedProvider("zai", a=a, b=b), MemoryStore()
    events: list[BaseModel] = []

    async def listener(event: BaseModel) -> None:
        events.append(event)

    session = await chat_session(a, store, [zai_extension(source)], listeners=[listener])
    await session.prompt("Hello?")
    await session.wait_for_idle()
    with caplog.at_level(logging.INFO, logger="otter_chat_session.service"):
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
        "running command model('zai', 'b', 'anthropic-messages', 'low') from extensions[0] (chat_model_extension)",
        "extensions[0] (chat_model_extension) set the model from the model command",
        "extensions[0] (chat_model_extension) appended a model_change entry from the model command",
    ]


async def test_the_command_without_arguments_says_which_model_the_session_is_on() -> None:
    a, b = ScriptedModel(), ScriptedModel()
    source = ScriptedProvider("zai", a=a, b=b)
    session = await chat_session(a, MemoryStore(), [zai_extension(source)])

    assert await session.command("model") is None  # the host's model, which it can't name
    await session.command("model", "zai", "b", "chat-completions", "low")
    assert await session.command("model") == {"provider": "zai", "model": "b", "protocol": "chat-completions", "thinking": "low"}
    assert source.asked == [("zai", "b", "chat-completions", "low")]  # nothing built to answer


async def test_a_resumed_session_starts_on_its_last_switch() -> None:
    a, b, c = ScriptedModel(), ScriptedModel(), ScriptedModel(["From C."])
    source = ScriptedProvider("zai", a=a, b=b, c=c)
    store = MemoryStore([*started(user("Hello?"), said("From A.")), change("b", "anthropic-messages", "high"), change("c")])

    session = await chat_session(a, store, [zai_extension(source)])
    await session.prompt("And now?")
    await session.wait_for_idle()

    assert source.asked == [("zai", "c", "chat-completions", "low")]  # only the last switch is built
    assert a.seen == b.seen == []
    assert c.seen == [[user("Hello?"), said("From A."), user("And now?")]]
    assert await session.command("model") == {"provider": "zai", "model": "c", "protocol": "chat-completions", "thinking": "low"}


async def test_a_new_session_starts_on_the_host_s_model() -> None:
    a = ScriptedModel(["From A."])
    session = await chat_session(a, MemoryStore(), [zai_extension(ScriptedProvider("zai"))])
    await session.prompt("Hello?")
    await session.wait_for_idle()
    assert a.seen == [[user("Hello?")]]


@pytest.mark.parametrize(
    ("entry", "problem"),
    [
        (
            change("gone"),
            "extensions[0] (chat_model_extension) failed: ChatModelExtensionError: entries[3]: can't rebuild the model "
            "zai/gone: LookupError: no model zai/gone",
        ),
        (
            SessionEntry(type=MODEL_CHANGE, data={"provider": "zai"}),
            "extensions[0] (chat_model_extension) failed: ChatModelExtensionError: entries[3]: a model_change entry's data "
            "doesn't fit: model: Field required",
        ),
        (  # an entry from before the protocol was required: refused, not guessed
            SessionEntry(type=MODEL_CHANGE, data={"provider": "zai", "model": "a", "thinking": "low"}),
            "extensions[0] (chat_model_extension) failed: ChatModelExtensionError: entries[3]: a model_change entry's data "
            "doesn't fit: protocol: Field required",
        ),
        (  # one from before the thinking level was required
            change("a", thinking=None),
            "extensions[0] (chat_model_extension) failed: ChatModelExtensionError: entries[3]: a model_change entry's data "
            "doesn't fit: thinking: Input should be 'none', 'minimal', 'low', 'medium', 'high', 'xhigh' or 'max'",
        ),
    ],
)
async def test_a_stored_switch_that_cant_be_rebuilt_fails_the_build(entry: SessionEntry, problem: str) -> None:
    a = ScriptedModel()
    store = MemoryStore([*started(user("Hello?"), said("From A.")), entry])
    with pytest.raises(ChatSessionError) as raised:
        await chat_session(a, store, [zai_extension(ScriptedProvider("zai", a=a))])
    assert str(raised.value) == problem
    assert len(store.kept) == 4  # nothing written


@pytest.mark.parametrize(
    ("args", "raised", "problem"),
    [
        (("zai",), ChatModelExtensionError, "the model command takes a provider, a model, a protocol and a thinking level, or nothing"),
        (("zai", "b", "chat-completions"), ChatModelExtensionError, "the model command takes a provider, a model, a protocol and a thinking level"),
        (("zai", "b", "carrier-pigeon", "low"), ValueError, "zai speaks chat-completions or anthropic-messages, not 'carrier-pigeon'"),
        (("zai", "b", "chat-completions", "lots"), ChatModelExtensionError, "the model command's arguments don't fit: thinking: Input should be"),
        (("zai", "nope", "chat-completions", "low"), LookupError, "no model zai/nope"),
    ],
)
async def test_a_switch_that_fails_changes_nothing(args: tuple[Any, ...], raised: type[Exception], problem: str) -> None:
    a, b = ScriptedModel(["From A."]), ScriptedModel()
    store = MemoryStore()
    session = await chat_session(a, store, [zai_extension(ScriptedProvider("zai", a=a, b=b))])
    with pytest.raises(raised, match=problem):
        await session.command("model", *args)
    await session.prompt("Hello?")
    await session.wait_for_idle()
    assert len(a.seen) == 1
    assert await session.command("model") is None
    assert all(entry.type != MODEL_CHANGE for entry in store.kept)


# --- the thinking command --------------------------------------------------------------------


async def test_thinking_changes_only_the_level_and_keeps_the_switch() -> None:
    a, b = ScriptedModel(), ScriptedModel(["From B."])
    source, store = ScriptedProvider("zai", b=b), MemoryStore()
    session = await chat_session(a, store, [zai_extension(source)])
    await session.command("model", "zai", "b", "anthropic-messages", "low")

    switch = {"provider": "zai", "model": "b", "protocol": "anthropic-messages", "thinking": "high"}
    assert await session.command("thinking", "high") == switch
    assert await session.command("thinking") == "high"
    assert await session.command("model") == switch
    assert source.asked == [("zai", "b", "anthropic-messages", "low"), ("zai", "b", "anthropic-messages", "high")]
    assert [entry.data for entry in store.kept if entry.type == MODEL_CHANGE] == [{**switch, "thinking": "low"}, switch]

    await session.prompt("Hello?")
    await session.wait_for_idle()
    assert b.seen == [[user("Hello?")]]


async def test_thinking_changes_the_level_of_a_resumed_switch() -> None:
    source = ScriptedProvider("zai", b=ScriptedModel())
    store = MemoryStore([*started(), change("b", "anthropic-messages", "low")])
    session = await chat_session(ScriptedModel(), store, [zai_extension(source)])
    assert await session.command("thinking") == "low"
    await session.command("thinking", "none")
    assert source.asked[-1] == ("zai", "b", "anthropic-messages", "none")

    resumed = await chat_session(ScriptedModel(), store, [zai_extension(source)])
    assert await resumed.command("thinking") == "none"


async def test_thinking_on_the_host_s_model_is_refused() -> None:
    source, store = ScriptedProvider("zai"), MemoryStore()
    session = await chat_session(ScriptedModel(), store, [zai_extension(source)])
    assert await session.command("thinking") is None
    with pytest.raises(ChatModelExtensionError, match="on the model its host gave: choose one with the model command first$"):
        await session.command("thinking", "high")
    assert source.asked == []
    assert [entry.type for entry in store.kept] == [SESSION]


async def test_a_thinking_change_that_fails_changes_nothing() -> None:
    source, store = ScriptedProvider("zai", b=ScriptedModel()), MemoryStore()
    session = await chat_session(ScriptedModel(), store, [zai_extension(source)])
    await session.command("model", "zai", "b", "chat-completions", "low")

    with pytest.raises(ChatModelExtensionError, match="^the thinking command's level doesn't fit: thinking: Input should be"):
        await session.command("thinking", "lots")
    del source.scripted["b"]  # now it can't be built
    with pytest.raises(LookupError, match="^no model zai/b$"):
        await session.command("thinking", "high")
    assert await session.command("thinking") == "low"
    assert [entry.type for entry in store.kept] == [SESSION, MODEL_CHANGE]


# --- API keys --------------------------------------------------------------------------------

ZAI = "zai-coding-plan"
VARIABLE = "ZAI_CODING_PLAN_API_KEY"


def two() -> Catalog:
    """A catalog of two stand-in providers with the real ones' ids: nothing is called."""
    models = {"glm-5.4": ScriptedModel(), "glm-5.3": ScriptedModel()}
    return catalog([ScriptedProvider(ZAI, **models), ScriptedProvider("openai", **{"gpt-6-luna": ScriptedModel()})])


@pytest.mark.parametrize(
    ("provider", "variable"),
    [("zai-coding-plan", VARIABLE), ("openrouter", "OPENROUTER_API_KEY"), ("x.ai v2", "X_AI_V2_API_KEY")],
)
def test_the_variable_follows_from_the_provider_id(provider: str, variable: str) -> None:
    assert api_key_variable(provider) == variable


class Recording:
    """A lookup that keeps which providers it was asked for and answers from `keys`."""

    def __init__(self, **keys: str) -> None:
        self.keys = keys
        self.asked: list[str] = []

    async def __call__(self, provider: str, /) -> SecretStr | None:
        self.asked.append(provider)
        key = self.keys.get(provider.replace("-", "_"))
        return SecretStr(key) if key is not None else None


async def switch(extension: Any, *args: str) -> tuple[Any, MemoryStore]:
    store = MemoryStore()
    session = await chat_session(ScriptedModel(), store, [extension])
    return await session.command("model", *args), store


async def test_with_no_arguments_keys_come_from_the_environment_and_are_never_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(VARIABLE, "stand-in-env-key")
    with caplog.at_level(logging.DEBUG):
        returned, store = await switch(chat_model_extension(two()), ZAI, "glm-5.4", "chat-completions", "low")

    assert returned == {"provider": ZAI, "model": "glm-5.4", "protocol": "chat-completions", "thinking": "low"}
    assert [entry.type for entry in store.kept] == [SESSION, MODEL_CHANGE]
    assert f"API key for {ZAI} from {VARIABLE}" in caplog.messages
    assert "stand-in-env-key" not in caplog.text


@pytest.mark.parametrize("value", [None, ""])
async def test_an_unset_or_empty_variable_is_no_key(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(VARIABLE, raising=False)
    else:
        monkeypatch.setenv(VARIABLE, value)
    with pytest.raises(ChatModelExtensionError, match=f"^no API key for {ZAI}: set {VARIABLE}$"):
        await switch(chat_model_extension(two()), ZAI, "glm-5.4", "chat-completions", "low")


async def test_given_keys_come_first_then_the_fallback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(VARIABLE, "stand-in-env-key")
    fallback = Recording()
    with caplog.at_level(logging.INFO):
        await switch(chat_model_extension(two(), given_api_keys({ZAI: SecretStr("given")}, fallback)), ZAI, "glm-5.4", "chat-completions", "low")
    assert fallback.asked == []  # never asked: the given key was there
    assert f"API key for {ZAI} from the given keys" in caplog.messages

    caplog.clear()
    with caplog.at_level(logging.INFO):
        await switch(chat_model_extension(two(), given_api_keys({}, environment_api_keys())), ZAI, "glm-5.4", "chat-completions", "low")
    assert f"API key for {ZAI} from {VARIABLE}" in caplog.messages

    empty = Recording(zai_coding_plan="from-the-fallback")
    await switch(chat_model_extension(two(), given_api_keys({ZAI: SecretStr("")}, empty)), ZAI, "glm-5.4", "chat-completions", "low")
    assert empty.asked == [ZAI]  # an empty given key is no key


@pytest.mark.parametrize(
    ("fallback", "problem"),
    [
        (None, f"no API key for {ZAI}: give it in the given keys"),
        (environment_api_keys(), f"no API key for {ZAI}: give it in the given keys or set {VARIABLE}"),
        (Recording(), f"no API key for {ZAI}: give it in the given keys"),  # a lookup with no hint
    ],
)
async def test_a_missing_key_says_how_to_give_one(
    monkeypatch: pytest.MonkeyPatch, fallback: Any, problem: str
) -> None:
    monkeypatch.delenv(VARIABLE, raising=False)
    store = MemoryStore()
    session = await chat_session(ScriptedModel(), store, [chat_model_extension(two(), given_api_keys({}, fallback))])
    with pytest.raises(ChatModelExtensionError) as raised:
        await session.command("model", ZAI, "glm-5.4", "chat-completions", "low")
    assert str(raised.value) == problem
    assert await session.command("model") is None
    assert [entry.type for entry in store.kept] == [SESSION]


async def test_a_key_is_looked_up_only_for_the_provider_built_each_time_it_is_built() -> None:
    keys = Recording(zai_coding_plan="k")
    store = MemoryStore()
    session = await chat_session(ScriptedModel(), store, [chat_model_extension(two(), keys)])
    await session.command("model", ZAI, "glm-5.4", "chat-completions", "low")
    await session.command("model")  # nothing built
    await session.command("model", ZAI, "glm-5.3", "anthropic-messages", "low")
    assert keys.asked == [ZAI, ZAI]


async def test_a_provider_the_catalog_doesn_t_have_is_refused_before_any_key_is_looked_up() -> None:
    keys = Recording(openai="k")
    store = MemoryStore()
    session = await chat_session(ScriptedModel(), store, [chat_model_extension(two(), keys)])
    with pytest.raises(CatalogError) as raised:
        await session.command("model", "openia", "gpt-6-luna", "chat-completions", "low")
    assert str(raised.value) == "the catalog has no provider 'openia'; did you mean 'openai'? It has zai-coding-plan and openai"
    assert keys.asked == []
    assert [entry.type for entry in store.kept] == [SESSION]


async def test_the_catalog_s_providers_are_the_only_ones_offered() -> None:
    keys = Recording(zai_coding_plan="k", openai="k")
    only = catalog([ScriptedProvider(ZAI, **{"glm-5.4": ScriptedModel()})])
    session = await chat_session(ScriptedModel(), MemoryStore(), [chat_model_extension(only, keys)])
    await session.command("model", ZAI, "glm-5.4", "anthropic-messages", "low")
    with pytest.raises(CatalogError, match="^the catalog has no provider 'openai'; it has zai-coding-plan$"):
        await session.command("model", "openai", "gpt-6-luna", "chat-completions", "low")
    assert keys.asked == [ZAI]


async def test_a_lookup_that_fails_fails_the_switch() -> None:
    class Vault:
        async def __call__(self, provider: str, /) -> SecretStr | None:
            raise RuntimeError("the vault can't be reached")

    with pytest.raises(ChatModelExtensionError) as raised:
        await switch(chat_model_extension(two(), Vault()), ZAI, "glm-5.4", "chat-completions", "low")
    assert str(raised.value) == f"the API key lookup failed for {ZAI}: RuntimeError: the vault can't be reached"


async def test_resuming_looks_up_the_stored_switch_s_key(monkeypatch: pytest.MonkeyPatch) -> None:
    entries = [*started(user("Hello?"), said("Hello.")), SessionEntry(type=MODEL_CHANGE, data={"provider": ZAI, "model": "glm-5.4", "protocol": "anthropic-messages", "thinking": "low"})]
    host = ScriptedModel()

    monkeypatch.setenv(VARIABLE, "stand-in-env-key")
    session = await chat_session(host, MemoryStore(entries), [chat_model_extension(two())])
    assert (await session.command("model"))["model"] == "glm-5.4"

    monkeypatch.delenv(VARIABLE)
    with pytest.raises(ChatSessionError) as raised:
        await chat_session(host, MemoryStore(entries), [chat_model_extension(two())])
    assert str(raised.value) == (
        f"extensions[0] (chat_model_extension) failed: ChatModelExtensionError: entries[3]: can't rebuild the model "
        f"{ZAI}/glm-5.4: no API key for {ZAI}: set {VARIABLE}"
    )


def test_what_the_extension_can_t_be_made_with() -> None:
    with pytest.raises(ChatModelExtensionError, match="^catalog must be a model catalog .with provider.. and model..., not ScriptedProvider$"):
        chat_model_extension(ScriptedProvider(ZAI))  # type: ignore[arg-type]  # the runtime guard: a provider is not a catalog
    with pytest.raises(ChatModelExtensionError, match="^catalog must be a model catalog .with provider.. and model..., not str$"):
        chat_model_extension("zai-coding-plan")  # type: ignore[arg-type]  # the runtime guard
    with pytest.raises(ChatModelExtensionError, match="^api_keys must be an API key lookup, not str$"):
        chat_model_extension(two(), "ZAI_KEY")  # type: ignore[arg-type]  # the runtime guard
    with pytest.raises(ChatModelExtensionError, match="^the fallback must be an API key lookup, not dict$"):
        given_api_keys({}, {})  # type: ignore[arg-type]  # the runtime guard

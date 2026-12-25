import inspect
import logging
from collections.abc import AsyncGenerator, Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import JsonValue, SecretStr, ValidationError

from otter_bash_extension.service import BashExtensionError, bash_extension
from otter_chat_catalog.service import CatalogError
from otter_chat_loop.interfaces import ConversationMessage
from otter_chat_model_extension.service import ChatModelExtensionError, chat_model_extension, given_api_keys
from otter_chat_session import chat_session, with_extensions
from otter_chat_session.interfaces import Extension, ExtensionCommandContext, ExtensionContext, SessionEntry
from otter_chat_session.service import ChatSession, ChatSessionError
from otter_chat_stream.conversation import AssistantMessage, TextBlock
from otter_chat_stream.events import AssistantMessageEvent, StreamEvent
from otter_coding_agent.config import CodingPreset
from otter_coding_agent.service import CodingAgentError, with_coding
from otter_tools.config import Tool as ToolDefinition
from otter_tools.conversation import ToolCallBlock


class MemoryStore:
    def __init__(self) -> None:
        self.kept: list[SessionEntry] = []

    async def entries(self) -> list[SessionEntry]:
        return list(self.kept)

    async def append(self, type: str, data: JsonValue) -> None:
        self.kept.append(SessionEntry(type=type, data=data))


class ScriptedModel:
    """Plays its turns in order, keeping what each call was sent."""

    def __init__(self, *turns: AssistantMessageEvent) -> None:
        self.turns = list(turns)
        self.system_messages: list[str | None] = []
        self.tools: list[list[str]] = []
        self.seen: list[list[ConversationMessage]] = []

    async def __call__(
        self,
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition] = (),
    ) -> AsyncGenerator[StreamEvent]:
        self.system_messages.append(system_message)
        self.tools.append([tool.name for tool in tools])
        self.seen.append(list(messages))
        yield self.turns[len(self.seen) - 1]


def bash_call(command: str) -> AssistantMessageEvent:
    block = ToolCallBlock(type="tool_call", id="call-1", name="bash", arguments={"command": command})
    message = AssistantMessage(role="assistant", content=[block])
    return AssistantMessageEvent(message=message, reason="tool_calls", provider_reason="tool_use")


def done() -> AssistantMessageEvent:
    message = AssistantMessage(role="assistant", content=[TextBlock(type="text", text="Done.")])
    return AssistantMessageEvent(message=message, reason="stop", provider_reason="end_turn")


def tool_result(model: ScriptedModel) -> str:
    """What the model was sent back from its bash call."""
    last = model.seen[-1][-1]
    assert last.role == "tool"
    return str(last.content)


def commands(name: str) -> Extension:
    async def extension(api: ExtensionContext) -> None:
        async def command(context: ExtensionCommandContext) -> str:
            return name

        api.register_command(name, command)

    extension.__name__ = name
    return extension


class ScriptedCatalog:
    """A catalog of one stand-in provider, zai, with one stand-in model, b."""

    def __init__(self) -> None:
        self.model_b = ScriptedModel()

    def provider(self, provider_id: str, /) -> object:
        if provider_id != "zai":
            raise LookupError(f"no provider {provider_id}")
        return provider_id

    def model(self, provider: str, model: str, *, protocol: str, api_key: SecretStr, thinking: Any = None) -> Any:
        if (provider, model) != ("zai", "b"):
            raise LookupError(f"no model {provider}/{model}")
        return self.model_b


def scripted_models() -> Extension:
    """A model extension over the stand-in catalog, its key given."""
    return chat_model_extension(ScriptedCatalog(), given_api_keys({"zai": SecretStr("stand-in-key")}))


# --- defaults ---------------------------------------------------------------------------------


async def test_the_model_extension_and_bash_come_first_and_the_rest_is_the_factory_s(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    model = ScriptedModel(done())
    with caplog.at_level(logging.INFO, logger="otter_chat_session"):
        session = await with_coding(chat_session, tmp_path)(model, MemoryStore())
    assert session.commands() == ["model", "thinking"]
    assert [message for message in caplog.messages if "registered" in message] == [
        "extensions[0] (chat_model_extension) registered command model",
        "extensions[0] (chat_model_extension) registered command thinking",
        "extensions[1] (bash_extension) registered tool bash",
    ]

    await session.prompt("Hello")
    await session.wait_for_idle()
    assert model.system_messages == [""]  # chat_session's default: with_coding adds no prompt
    assert model.tools == [["bash"]]


async def test_the_default_model_extension_offers_zai_coding_plan_and_openai(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for variable in ("ZAI_CODING_PLAN_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(variable, raising=False)
    session = await with_coding(chat_session, tmp_path)(ScriptedModel(), MemoryStore())
    # a provider the catalog has gets as far as its key; one it doesn't is refused before that
    with pytest.raises(ChatModelExtensionError, match="^no API key for zai-coding-plan: set ZAI_CODING_PLAN_API_KEY$"):
        await session.command("model", "zai-coding-plan", "glm-5.4", "chat-completions", "low")
    with pytest.raises(ChatModelExtensionError, match="^no API key for openai: set OPENAI_API_KEY$"):
        await session.command("model", "openai", "gpt-6-luna", "chat-completions", "low")
    with pytest.raises(CatalogError, match="^the catalog has no provider 'anthropic'"):
        await session.command("model", "anthropic", "claude-opus-5-5", "anthropic-messages", "low")


def test_the_result_keeps_the_factory_s_signature(tmp_path: Path) -> None:
    start = with_coding(chat_session, tmp_path)
    assert inspect.signature(start) == inspect.signature(chat_session)
    assert start.__name__ == "chat_session"


async def test_bash_commands_start_in_cwd(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("hi\n")
    model = ScriptedModel(bash_call("pwd && ls"), done())
    session = await with_coding(chat_session, tmp_path)(model, MemoryStore())
    await session.prompt("Go")
    await session.wait_for_idle()
    assert tool_result(model) == f"{tmp_path.resolve()}\nnotes.txt\n\n[exit code 0]"


async def test_the_factory_s_other_arguments_pass_through(tmp_path: Path) -> None:
    model = ScriptedModel(done())
    session = await with_coding(chat_session, tmp_path)(model, MemoryStore(), system_message="Only French.")
    await session.prompt("Hello")
    await session.wait_for_idle()
    assert model.system_messages == ["Only French."]


async def test_one_result_builds_sessions_that_don_t_share_state(tmp_path: Path) -> None:
    start = with_coding(chat_session, tmp_path, CodingPreset(model_extension=scripted_models()))
    first = await start(ScriptedModel(), MemoryStore())
    second = await start(ScriptedModel(), MemoryStore())
    await first.command("model", "zai", "b", "chat-completions", "low")
    assert await first.command("model") == {"provider": "zai", "model": "b", "protocol": "chat-completions", "thinking": "low"}
    assert await second.command("model") is None


# --- the preset and extensions given ----------------------------------------------------------


async def test_preset_bash_extension_replaces_the_default_bash(tmp_path: Path) -> None:
    model = ScriptedModel(bash_call("echo $GREETING"), done())
    mine = bash_extension(tmp_path, env={"GREETING": "hi"})
    session = await with_coding(chat_session, tmp_path, CodingPreset(bash_extension=mine))(model, MemoryStore())
    await session.prompt("Go")
    await session.wait_for_idle()
    assert tool_result(model) == "hi\n\n[exit code 0]"


async def test_preset_model_extension_replaces_the_default_model_extension(tmp_path: Path) -> None:
    preset = CodingPreset(model_extension=scripted_models())
    session = await with_coding(chat_session, tmp_path, preset)(ScriptedModel(), MemoryStore())
    assert await session.command("model", "zai", "b", "chat-completions", "low") == {
        "provider": "zai",
        "model": "b",
        "protocol": "chat-completions",
        "thinking": "low",
    }


async def test_extensions_given_come_after_with_coding_s(tmp_path: Path) -> None:
    session = await with_coding(chat_session, tmp_path)(ScriptedModel(), MemoryStore(), [commands("mine")])
    assert session.commands() == ["model", "thinking", "mine"]


@pytest.mark.parametrize(
    ("coding_outside", "expected"), [(True, ["audit", "model", "thinking"]), (False, ["model", "thinking", "audit"])]
)
async def test_stacked_the_innermost_preset_comes_first(
    tmp_path: Path, coding_outside: bool, expected: list[str]
) -> None:
    if coding_outside:
        start = with_coding(with_extensions(chat_session, [commands("audit")]), tmp_path)
    else:
        start = with_extensions(with_coding(chat_session, tmp_path), [commands("audit")])
    session = await start(ScriptedModel(), MemoryStore())
    assert session.commands() == expected


async def test_it_wraps_a_function_of_the_caller_s_own(tmp_path: Path) -> None:
    async def brief(model: ScriptedModel, extensions: list[Extension] = []) -> ChatSession:  # noqa: B006
        return await chat_session(model, MemoryStore(), extensions, system_message="Be brief.")

    model = ScriptedModel(done())
    session = await with_coding(brief, tmp_path)(model)
    await session.prompt("Hello")
    await session.wait_for_idle()
    assert session.commands() == ["model", "thinking"]
    assert model.system_messages == ["Be brief."]
    assert model.tools == [["bash"]]


async def test_a_second_bash_extension_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ChatSessionError) as raised:
        await with_coding(chat_session, tmp_path)(ScriptedModel(), MemoryStore(), [bash_extension(tmp_path)])
    assert str(raised.value) == (
        "extensions[2] (bash_extension): a tool named 'bash' is already registered by extensions[1] (bash_extension)"
    )


# --- what it refuses, when it's applied -------------------------------------------------------


def test_an_unknown_preset_slot_is_refused() -> None:
    with pytest.raises(ValidationError, match="bash_extention"):
        CodingPreset.model_validate({"bash_extention": bash_extension})


def test_a_slot_that_isn_t_an_extension_is_refused(tmp_path: Path) -> None:
    preset = CodingPreset.model_validate({"bash_extension": "not an extension"})  # the slots aren't validated
    with pytest.raises(CodingAgentError, match="^with_coding: preset.bash_extension must be an extension, not str$"):
        with_coding(chat_session, tmp_path, preset)


def test_a_preset_that_isn_t_a_coding_preset_is_refused(tmp_path: Path) -> None:
    with pytest.raises(CodingAgentError, match="^with_coding: preset must be a CodingPreset, not dict$"):
        with_coding(chat_session, tmp_path, {})  # type: ignore[arg-type]  # the runtime guard


def test_a_cwd_that_doesn_t_exist_is_refused_by_the_default_bash(tmp_path: Path) -> None:
    with pytest.raises(BashExtensionError, match="^cwd must be an existing directory: .*missing isn't$"):
        with_coding(chat_session, tmp_path / "missing")


def test_a_function_that_isn_t_async_is_refused(tmp_path: Path) -> None:
    def plain(model: object, extensions: list[Extension] = []) -> ChatSession:  # noqa: B006
        raise AssertionError

    with pytest.raises(CodingAgentError, match="^with_coding wraps an async function like chat_session; plain isn't one$"):
        with_coding(plain, tmp_path)  # type: ignore[type-var]  # the runtime guard


async def test_a_function_without_an_extensions_parameter_is_refused(tmp_path: Path) -> None:
    async def bare(model: object) -> ChatSession:
        raise AssertionError

    with pytest.raises(CodingAgentError, match="with an extensions parameter; bare has none$"):
        with_coding(bare, tmp_path)

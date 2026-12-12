import json
from collections.abc import AsyncGenerator, Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import JsonValue

import otter_core.components
from otter_agent_loop.cli import PACKAGE, app
from otter_agent_loop.config import RunConfig
from otter_agent_loop.interfaces import ConversationMessage, ToolDefinition, ToolOutput
from otter_core.components import Component, registered
from otter_core.config import BaseConfig, ConfigError, load_config
from otter_core.paths import ROOT_ENV_VAR
from otter_core.runs.recorder import RECORD_ENV_VAR
from otter_model_stream.config import ToolMessage
from otter_model_stream.events import (
    Finish,
    Message,
    ReplyMessage,
    ReplyText,
    ReplyToolCall,
    StreamEvent,
    TextDelta,
    ToolCall,
)

CONFIGS = Path(__file__).parents[1] / "configs"
PACKAGES = Path(__file__).parents[2]


# --- a fake model and toolset, registered as components of a package called "fake" -----------


class FakeModelConfig(BaseConfig):
    answer: str
    temperature: float = 1.0


class FakeModel:
    """Calls `echo` once if it was given tools, then answers; or answers straight away. Its
    component hands out the bound `stream`, as model-stream's and model-catalog's do."""

    def __init__(self, config: FakeModelConfig) -> None:
        self.config = config

    async def stream(
        self,
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[ToolDefinition] = (),
    ) -> AsyncGenerator[StreamEvent]:
        if tools and not isinstance(messages[-1], ToolMessage):
            arguments: dict[str, JsonValue] = {"text": "hi"}
            yield ToolCall(id="call_1", name="echo", arguments=arguments)
            yield Message(message=ReplyMessage(content=[ReplyToolCall(id="call_1", name="echo", arguments=arguments)]))
            yield Finish(reason="tool_calls", provider_reason="tool_use")
            return
        yield TextDelta(text=self.config.answer)
        yield Message(message=ReplyMessage(content=[ReplyText(text=self.config.answer)]))
        yield Finish(reason="stop", provider_reason="end_turn")


class FakeToolset(BaseConfig):
    prefix: str = ""


class Echo:
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.definition = ToolDefinition(name="echo", parameters={"type": "object"})

    async def __call__(self, arguments: dict[str, JsonValue] | str) -> ToolOutput:
        return ToolOutput(output=f"{self.prefix}{json.dumps(arguments)}")


FAKES: dict[str, Component[Any]] = {
    "fake.model": Component(FakeModelConfig, lambda config: FakeModel(config).stream),
    "fake.toolset": Component(FakeToolset, lambda config: [Echo(config.prefix)]),
    "other.model": Component(FakeModelConfig, lambda config: FakeModel(config).stream),
    "bad.model": Component(FakeModelConfig, lambda config: "not a model"),
}


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(otter_core.components, "registered", lambda: FAKES)
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path))
    for package, kind, name, text in [
        ("fake", "model", "polite", "answer: Thanks for asking.\n"),
        ("other", "model", "polite", "answer: Hello.\n"),
        ("fake", "toolset", "loud", "prefix: '!'\n"),
    ]:
        folder = tmp_path / "components" / package / kind
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.yaml").write_text(text, encoding="utf-8")
    return tmp_path


def command(root: Path, name: str, text: str) -> None:
    folder = root / "commands" / PACKAGE / "run"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.yaml").write_text(text, encoding="utf-8")


ASK = "messages: [{role: user, content: 'Hello?'}]\n"


async def run(*args: str) -> None:
    await app.run_async(list(args), result_action="return_value")


async def test_run_builds_named_components_and_prints_the_run(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    command(root, "echo", f"model: fake:polite\ntools: [fake:loud]\n{ASK}")
    await run("run", "echo")
    captured = capsys.readouterr()
    assert captured.out == '→ echo {"text": "hi"} (call_1)\nThanks for asking.\n'
    lines = captured.err.splitlines()
    assert lines[0] == "[turn 1]"
    assert lines[2].startswith("[← echo (call_1): ok · ")
    assert lines[3:5] == ["[turn 2]", "[finish: stop (end_turn)]"]
    assert lines[-1] == "[done: answered · 2 turns]"


async def test_json_prints_every_event(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    command(root, "echo", f"model: fake:polite\ntools: [fake:loud]\n{ASK}")
    await run("run", "echo", "--json")
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    results = [event for event in events if event["type"] == "tool_result"]
    assert [result["output"] for result in results] == ['!{"text": "hi"}']
    assert [event["type"] for event in events[-2:]] == ["transcript", "done"]


async def test_inline_components_and_no_tools(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    command(root, "inline", f"model: {{fake: {{answer: Inline.}}}}\n{ASK}")
    await run("run", "inline")
    assert capsys.readouterr().out == "Inline.\n"


async def test_the_record_holds_every_component_inline(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(RECORD_ENV_VAR, "1")
    command(root, "echo", f"model: fake:polite\ntools: [fake:loud]\nlimits: {{max_turns: 3}}\n{ASK}")
    await run("run", "echo")
    [run_dir] = (root / "runs" / PACKAGE / "run").iterdir()
    recorded = json.loads((run_dir / "config.json").read_text())
    assert recorded["model"] == {"fake": {"answer": "Thanks for asking."}}  # no defaults filled in
    assert recorded["tools"] == [{"fake": {"prefix": "!"}}]
    command(root, "replay", json.dumps(recorded))  # the record runs on its own
    await run("run", "replay")
    events = (run_dir / "events.jsonl").read_text().splitlines()
    assert json.loads(events[-1])["type"] == "done"


@pytest.mark.parametrize(
    ("model", "message"),
    [
        ("polite", r"model 'polite' must say which package builds it, as <package>:polite; did you mean fake:polite or other:polite\?"),
        ("nobody:polite", r"package 'nobody' builds no model components; packages that do: bad, fake, other"),
        ("fake:rude", r"no config named 'rude' in .*components/fake/model \(available: polite\)"),
    ],
)
async def test_references_say_what_exists(root: Path, model: str, message: str) -> None:
    command(root, "wrong", f"model: {model}\n{ASK}")
    with pytest.raises(ConfigError, match=message):
        await run("run", "wrong")


async def test_a_component_of_the_wrong_kind_is_refused(root: Path) -> None:
    command(root, "bad", f"model: {{bad: {{answer: x}}}}\n{ASK}")
    with pytest.raises(TypeError, match="bad built a str, which is not callable"):
        await run("run", "bad")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("model: fake:polite\nmessages: []\n", "at least one message"),
        (f"model: {{fake: {{answer: x}}, other: {{answer: y}}}}\n{ASK}", "one key, the package that builds it"),
    ],
)
def test_run_config_rules(text: str, message: str, tmp_path: Path) -> None:
    path = tmp_path / "run.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(path, RunConfig)


# --- the tracked reference configs ----------------------------------------------------------------


@pytest.mark.parametrize("path", sorted((CONFIGS / "commands" / "run").iterdir()), ids=lambda p: p.name)
def test_reference_runs_name_components_that_exist(path: Path) -> None:
    config = load_config(path, RunConfig)
    refs = [("model", config.model), *(("toolset", ref) for ref in config.tools)]
    for kind, ref in refs:
        assert isinstance(ref, str)
        package, name = ref.split(":")
        assert f"{package}.{kind}" in registered()
        assert (PACKAGES / package / "configs" / "components" / kind / f"{name}.yaml").is_file(), ref

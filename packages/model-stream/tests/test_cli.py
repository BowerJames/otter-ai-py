import io
import json
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from otter_core.config import ConfigError
from otter_core.paths import ROOT_ENV_VAR
from otter_core.runs.recorder import RECORD_ENV_VAR
from otter_model_stream import service
from otter_model_stream.cli import PACKAGE, app
from otter_model_stream.config import ModelConfig, StreamConfig
from otter_model_stream.events import (
    Finish,
    Message,
    ReasoningDelta,
    ReplyMessage,
    ReplyText,
    ReplyToolCall,
    StreamEvent,
    TextDelta,
    ToolCall,
    Usage,
)
from otter_model_stream.render import TextRenderer
from otter_model_stream.service import ModelStreamError

EVENTS: list[StreamEvent] = [
    ReasoningDelta(text="Check the weather."),
    TextDelta(text="Checking"),
    ToolCall(id="call_1", name="get_weather", arguments={"city": "Paris"}),
    Message(message=ReplyMessage(content=[
        ReplyText(text="Checking"), ReplyToolCall(id="call_1", name="get_weather", arguments={"city": "Paris"}),
    ])),
    Finish(reason="tool_calls", provider_reason="tool_use",
           usage=Usage(input_tokens=4442, output_tokens=5, cache_read_tokens=4416)),
]

MODEL = """
protocol: anthropic-messages
client: {base_url: https://llm.test, api_key: "${TEST_KEY}"}
request: {model: m, max_tokens: 100}
"""

CONVERSATION = """
messages:
  - role: user
    content: weather?
"""

INLINE_WITHOUT_MAX_TOKENS = """
model:
  protocol: anthropic-messages
  client: {base_url: https://llm.test, api_key: "${TEST_KEY}"}
  request: {model: m}
"""


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A local root with a model component, a command naming it, one writing a bad model inline,
    and one naming a component that doesn't exist."""
    root = tmp_path / "root"
    commands = root / "commands" / PACKAGE / "stream"
    commands.mkdir(parents=True)
    (root / "components" / PACKAGE / "model").mkdir(parents=True)
    (root / "components" / PACKAGE / "model" / "quick.yaml").write_text(MODEL, encoding="utf-8")
    (commands / "ask.yaml").write_text("model: quick\n" + CONVERSATION, encoding="utf-8")
    (commands / "bad.yaml").write_text(INLINE_WITHOUT_MAX_TOKENS + CONVERSATION, encoding="utf-8")
    (commands / "lost.yaml").write_text("model: missing\n" + CONVERSATION, encoding="utf-8")
    monkeypatch.setenv(ROOT_ENV_VAR, str(root))
    monkeypatch.setenv("TEST_KEY", "sk-test")
    return root


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[StreamConfig]:
    configs: list[StreamConfig] = []

    async def fake_stream(config: StreamConfig, *, client: object = None) -> AsyncGenerator[StreamEvent]:
        configs.append(config)
        for event in EVENTS:
            yield event

    monkeypatch.setattr(service, "stream", fake_stream)
    return configs


async def run(*args: str) -> None:
    await app.run_async(list(args), result_action="return_value")


async def test_stream_prints_text_tool_calls_and_summary(
    root: Path, sent: list[StreamConfig], capsys: pytest.CaptureFixture[str]
) -> None:
    await run("stream", "ask")

    captured = capsys.readouterr()
    assert captured.out == 'Checking\n→ get_weather {"city": "Paris"} (call_1)\n'
    assert captured.err == (
        "[reasoning]\nCheck the weather.\n[/reasoning]\n"
        "[finish: tool_calls (tool_use) · tokens: 4442 in (4416 cached), 5 out]\n"
    )
    assert isinstance(sent[0].model, ModelConfig) and sent[0].model.protocol == "anthropic-messages"


async def test_stream_json_prints_every_event(
    root: Path, sent: list[StreamConfig], capsys: pytest.CaptureFixture[str]
) -> None:
    await run("stream", "ask", "--json")
    adapter: TypeAdapter[StreamEvent] = TypeAdapter(StreamEvent)
    assert [adapter.validate_json(line) for line in capsys.readouterr().out.splitlines()] == EVENTS


async def test_protocol_mistakes_fail_before_a_run_is_recorded(
    root: Path, sent: list[StreamConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(RECORD_ENV_VAR, "1")
    with pytest.raises(ModelStreamError, match="max_tokens"):
        await run("stream", "bad")
    assert not sent
    assert not (root / "runs").exists()


async def test_stream_records_config_and_events(
    root: Path, sent: list[StreamConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(RECORD_ENV_VAR, "1")
    await run("stream", "ask")

    [run_dir] = (root / "runs" / PACKAGE / "stream").iterdir()
    assert [json.loads(line)["type"] for line in (run_dir / "events.jsonl").read_text().splitlines()] == [
        "reasoning", "text", "tool_call", "message", "finish",
    ]
    recorded = json.loads((run_dir / "config.json").read_text())
    assert recorded["model"]["request"] == {"model": "m", "max_tokens": 100}  # the component, in place of its name
    assert "sk-test" not in (run_dir / "config.json").read_text()


async def test_a_missing_component_is_named(root: Path, sent: list[StreamConfig]) -> None:
    with pytest.raises(ConfigError, match=r"no config named 'missing' in .*components/model-stream/model \(available: quick\)"):
        await run("stream", "lost")
    assert not sent


def test_summary_shows_cache_and_reasoning_parts_only_when_present() -> None:
    out, err = io.StringIO(), io.StringIO()
    renderer = TextRenderer(out, err)
    usage = Usage(input_tokens=905, output_tokens=7, cache_write_tokens=900, reasoning_tokens=3)
    renderer.render(Finish(reason="stop", provider_reason="stop", usage=usage))
    renderer.render(Finish(reason="other", provider_reason=None, usage=Usage(input_tokens=5, output_tokens=2)))
    assert err.getvalue() == (
        "[finish: stop (stop) · tokens: 905 in (900 written), 7 out (3 reasoning)]\n"
        "[finish: other · tokens: 5 in, 2 out]\n"
    )

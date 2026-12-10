import io
import json
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from otter_core.paths import ROOT_ENV_VAR
from otter_core.runs.recorder import RECORD_ENV_VAR
from otter_model_stream import service
from otter_model_stream.cli import PACKAGE, app
from otter_model_stream.config import StreamConfig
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

CONFIG = """
protocol: anthropic-messages
client: {base_url: https://llm.test, api_key: "${TEST_KEY}"}
request: {model: m, max_tokens: 100}
messages:
  - role: user
    content: weather?
"""


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "root"
    (root / "commands" / PACKAGE / "stream").mkdir(parents=True)
    (root / "commands" / PACKAGE / "stream" / "ask.yaml").write_text(CONFIG, encoding="utf-8")
    (root / "commands" / PACKAGE / "stream" / "bad.yaml").write_text(CONFIG.replace(", max_tokens: 100", ""), encoding="utf-8")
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
    assert sent[0].protocol == "anthropic-messages"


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
    assert "sk-test" not in (run_dir / "config.json").read_text()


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

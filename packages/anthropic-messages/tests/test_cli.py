import io
import json
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from otter_anthropic_messages import service
from otter_anthropic_messages.cli import PACKAGE, app
from otter_anthropic_messages.config import StreamConfig
from otter_anthropic_messages.events import (
    Finish,
    Message,
    ReplyMessage,
    ReplyText,
    ReplyToolUse,
    StreamEvent,
    TextDelta,
    ThinkingDelta,
    ToolUse,
    Usage,
)
from otter_anthropic_messages.render import TextRenderer
from otter_core.paths import ROOT_ENV_VAR
from otter_core.runs.recorder import RECORD_ENV_VAR

CALL = ToolUse(index=1, id="call_1", name="get_weather", input={"city": "Paris"})
EVENTS: list[StreamEvent] = [
    ThinkingDelta(index=0, text="Check the weather."),
    TextDelta(index=1, text="Checking"),
    CALL,
    Message(message=ReplyMessage(content=[
        ReplyText(text="Checking"), ReplyToolUse(id="call_1", name="get_weather", input={"city": "Paris"}),
    ])),
    Finish(reason="tool_use", usage=Usage(input_tokens=26, output_tokens=5, cache_read_input_tokens=4416)),
]

CONFIG = """
client:
  base_url: https://llm.test
  api_key: ${TEST_KEY}
request:
  model: m
  max_tokens: 100
  messages:
    - role: user
      content: weather?
"""


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "root"
    (root / "commands" / PACKAGE / "stream").mkdir(parents=True)
    (root / "commands" / PACKAGE / "stream" / "ask.yaml").write_text(CONFIG, encoding="utf-8")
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
        "[thinking]\nCheck the weather.\n[/thinking]\n[finish: tool_use · tokens: 26 in, 4416 cached, 5 out]\n"
    )
    assert sent[0].request.model == "m"


async def test_stream_json_prints_every_event(
    root: Path, sent: list[StreamConfig], capsys: pytest.CaptureFixture[str]
) -> None:
    await run("stream", "ask", "--json")
    adapter: TypeAdapter[StreamEvent] = TypeAdapter(StreamEvent)
    assert [adapter.validate_json(line) for line in capsys.readouterr().out.splitlines()] == EVENTS


async def test_stream_records_config_and_events(
    root: Path, sent: list[StreamConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(RECORD_ENV_VAR, "1")
    await run("stream", "ask")

    [run_dir] = (root / "runs" / PACKAGE / "stream").iterdir()
    assert [json.loads(line)["type"] for line in (run_dir / "events.jsonl").read_text().splitlines()] == [
        "thinking", "text", "tool_use", "message", "finish",
    ]
    config = (run_dir / "config.json").read_text()
    assert "sk-test" not in config and "**********" in config


def test_summary_shows_cache_writes_only_when_present() -> None:
    out, err = io.StringIO(), io.StringIO()
    renderer = TextRenderer(out, err)
    renderer.render(Finish(reason="end_turn", usage=Usage(input_tokens=5, output_tokens=2, cache_creation_input_tokens=900)))
    renderer.render(Finish(reason="end_turn", usage=Usage(input_tokens=5, output_tokens=2, cache_read_input_tokens=0)))
    assert err.getvalue() == (
        "[finish: end_turn · tokens: 5 in, 900 cache write, 2 out]\n[finish: end_turn · tokens: 5 in, 2 out]\n"
    )

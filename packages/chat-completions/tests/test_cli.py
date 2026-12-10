import json
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from otter_chat_completions import service
from otter_chat_completions.cli import app
from otter_chat_completions.config import StreamConfig
from otter_chat_completions.events import (
    Finish,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    Usage,
)
from otter_core.paths import ROOT_ENV_VAR
from otter_core.runs.recorder import RECORD_ENV_VAR

EVENTS: list[StreamEvent] = [
    ReasoningDelta(text="thinking"),
    TextDelta(text="Hel"),
    TextDelta(text="lo"),
    Finish(reason="stop", usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5, reasoning_tokens=1)),
]

CONFIG = """
client:
  base_url: https://llm.test/v1
  api_key: ${TEST_LLM_KEY}
request:
  model: from-config
  messages:
    - role: user
      content: hi
"""


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> list[StreamConfig]:
    """Replace the service with one that records its config and yields EVENTS."""
    configs: list[StreamConfig] = []

    async def fake_stream(config: StreamConfig, *, client: object = None) -> AsyncGenerator[StreamEvent]:
        configs.append(config)
        for event in EVENTS:
            yield event

    monkeypatch.setattr(service, "stream", fake_stream)
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    return configs


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "run.yaml"
    path.write_text(CONFIG, encoding="utf-8")
    return path


async def test_text_output(seen: list[StreamConfig], config_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    await app.run_async(["stream", str(config_file)], result_action="return_value")

    captured = capsys.readouterr()
    assert captured.out == "Hello\n"
    assert captured.err == "[reasoning]\nthinking\n[/reasoning]\n[finish: stop · tokens: 3 in, 2 out (1 reasoning)]\n"


async def test_json_output(seen: list[StreamConfig], config_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    await app.run_async(["stream", str(config_file), "--json"], result_action="return_value")

    captured = capsys.readouterr()
    adapter: TypeAdapter[StreamEvent] = TypeAdapter(StreamEvent)
    assert [adapter.validate_json(line) for line in captured.out.splitlines()] == EVENTS
    assert captured.err == ""


async def test_config_by_name(seen: list[StreamConfig], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path))
    config_dir = tmp_path / "commands" / "chat-completions" / "stream"
    config_dir.mkdir(parents=True)
    (config_dir / "named.yaml").write_text(CONFIG, encoding="utf-8")

    await app.run_async(["stream", "named"], result_action="return_value")

    assert seen[0].request.model == "from-config"
    assert seen[0].client.api_key.get_secret_value() == "sk-test"


async def test_text_output_prints_tool_calls_on_their_own_lines(
    seen: list[StreamConfig], config_file: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[StreamEvent] = [
        TextDelta(text="Checking."),
        ToolCallDelta(index=0, id="call_1", name="get_weather", arguments='{"city":'),
        ToolCallDelta(index=0, arguments='"Paris"}'),
        ToolCall(index=0, id="call_1", name="get_weather", arguments='{"city":"Paris"}'),
        ToolCall(index=1, id="call_2", name="get_weather", arguments='{"city":"Tokyo"}'),
        Finish(reason="tool_calls"),
    ]

    async def fake_stream(config: StreamConfig, *, client: object = None) -> AsyncGenerator[StreamEvent]:
        for event in events:
            yield event

    monkeypatch.setattr(service, "stream", fake_stream)
    await app.run_async(["stream", str(config_file)], result_action="return_value")

    captured = capsys.readouterr()
    assert captured.out == (
        "Checking.\n"
        '→ get_weather {"city":"Paris"} (call_1)\n'
        '→ get_weather {"city":"Tokyo"} (call_2)\n'
    )
    assert captured.err == "[finish: tool_calls]\n"


async def test_recorded_run_holds_config_and_events(
    seen: list[StreamConfig], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "root"
    (root / "commands" / "chat-completions" / "stream").mkdir(parents=True)
    (root / "commands" / "chat-completions" / "stream" / "my-run.yaml").write_text(CONFIG, encoding="utf-8")
    monkeypatch.setenv(ROOT_ENV_VAR, str(root))
    monkeypatch.setenv(RECORD_ENV_VAR, "1")

    await app.run_async(["stream", "my-run", "--json"], result_action="return_value")

    [run] = (root / "runs" / "chat-completions" / "stream").iterdir()
    assert run.name.split("-")[2:-1] == ["my", "run"]
    adapter: TypeAdapter[StreamEvent] = TypeAdapter(StreamEvent)
    assert [adapter.validate_json(line) for line in (run / "events.jsonl").read_text().splitlines()] == EVENTS
    assert json.loads((run / "config.json").read_text())["client"]["api_key"] == "**********"
    record = json.loads((run / "run.json").read_text())
    assert (record["status"], record["events"], record["config"]) == ("ok", len(EVENTS), "my-run")
    captured = capsys.readouterr()
    assert captured.err == f"[run: {run}]\n[run ok: {run}]\n"
    assert [adapter.validate_json(line) for line in captured.out.splitlines()] == EVENTS


async def test_no_run_is_recorded_when_off(
    seen: list[StreamConfig], config_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path / "root"))
    await app.run_async(["stream", str(config_file)], result_action="return_value")
    assert not (tmp_path / "root").exists()

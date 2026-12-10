import json
import shutil
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import TypeAdapter

import otter_model_stream.service as model_stream
from otter_core.paths import ROOT_ENV_VAR
from otter_core.runs.recorder import RECORD_ENV_VAR
from otter_model_catalog import service
from otter_model_catalog.cli import PACKAGE, app
from otter_model_catalog.events import Resolution, UpdateSummary
from otter_model_catalog.service import META_FILE, SnapshotMeta
from otter_model_stream.config import StreamConfig
from otter_model_stream.events import Finish, StreamEvent, TextDelta

EVENTS: list[StreamEvent] = [TextDelta(text="Hello"), Finish(reason="stop", provider_reason="stop")]

STREAM = """
provider: zai-coding-plan
model: glm-5.4
thinking: medium
system_message: Be brief.
messages:
  - role: user
    content: hi
"""


@pytest.fixture
def root(tmp_path: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A local root whose catalog data folder holds the fixture snapshot."""
    root = tmp_path / "root"
    shutil.copytree(data_dir, root / "data" / PACKAGE)
    (root / "commands" / PACKAGE / "stream").mkdir(parents=True)
    (root / "commands" / PACKAGE / "stream" / "hi.yaml").write_text(STREAM, encoding="utf-8")
    monkeypatch.setenv(ROOT_ENV_VAR, str(root))
    return root


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[StreamConfig]:
    """Replace model-stream streaming with one that records the config and yields EVENTS."""
    configs: list[StreamConfig] = []

    async def fake_stream(config: StreamConfig, *, client: object = None) -> AsyncGenerator[StreamEvent]:
        configs.append(config)
        for event in EVENTS:
            yield event

    monkeypatch.setattr(model_stream, "stream", fake_stream)
    return configs


async def run(*args: str) -> None:
    await app.run_async(list(args), result_action="return_value")


async def test_stream_prints_the_thinking_choice(
    root: Path, sent: list[StreamConfig], capsys: pytest.CaptureFixture[str]
) -> None:
    await run("stream", "hi")

    captured = capsys.readouterr()
    assert captured.out == "Hello\n"
    assert captured.err == (
        "[model-catalog: chat-completions (models.dev) · thinking: medium → effort: high]\n[finish: stop (stop)]\n"
    )
    [config] = sent
    assert config.protocol == "chat-completions"
    assert config.request["reasoning_effort"] == "high"
    assert config.system_message == "Be brief."


async def test_stream_json_starts_with_the_resolution(
    root: Path, sent: list[StreamConfig], capsys: pytest.CaptureFixture[str]
) -> None:
    await run("stream", "hi", "--json")

    first, *rest = capsys.readouterr().out.splitlines()
    resolution = Resolution.model_validate_json(first)
    assert (resolution.provider, resolution.model) == ("zai-coding-plan", "glm-5.4")
    assert resolution.client["api_key"] == "${ZAI_CODING_API_KEY}"
    adapter: TypeAdapter[StreamEvent] = TypeAdapter(StreamEvent)
    assert [adapter.validate_json(line) for line in rest] == EVENTS


async def test_stream_records_the_resolution_then_events(
    root: Path, sent: list[StreamConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(RECORD_ENV_VAR, "1")
    await run("stream", "hi")

    [run_dir] = (root / "runs" / PACKAGE / "stream").iterdir()
    lines = (run_dir / "events.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["type"] == "resolution"
    assert [json.loads(line)["type"] for line in lines[1:]] == ["text", "finish"]
    assert "sk-test" not in (run_dir / "events.jsonl").read_text()


async def test_stream_applies_a_local_catalog_file(root: Path, sent: list[StreamConfig]) -> None:
    (root / "components" / PACKAGE / "catalog").mkdir(parents=True)
    (root / "components" / PACKAGE / "catalog" / "mine.yaml").write_text(
        "providers:\n  zai-coding-plan:\n    protocols:\n      chat-completions:\n        request: {max_tokens: 77}\n",
        encoding="utf-8",
    )
    (root / "commands" / PACKAGE / "stream" / "hi.yaml").write_text("catalog: mine\n" + STREAM, encoding="utf-8")
    await run("stream", "hi")
    assert sent[0].request["max_tokens"] == 77


async def test_stream_over_a_chosen_protocol(
    root: Path, sent: list[StreamConfig], capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "commands" / PACKAGE / "stream" / "hi.yaml").write_text("protocol: anthropic-messages\n" + STREAM, encoding="utf-8")
    await run("stream", "hi")
    assert sent[0].protocol == "anthropic-messages"
    assert sent[0].caching is not None and sent[0].caching.system == "1h"
    assert "[model-catalog: anthropic-messages (asked for) · thinking: medium → effort: high (budget 4095)" in (
        capsys.readouterr().err
    )


async def test_list_shows_configured_providers(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    await run("list")
    captured = capsys.readouterr()
    names = [line.split()[0] for line in captured.out.splitlines()]
    assert names == ["zai-coding-plan/glm-5.3", "zai-coding-plan/glm-5.3-flash", "zai-coding-plan/glm-5.4"]
    assert "effort low|high|max" in captured.out
    assert captured.err == "3 models\n"


async def test_list_all_providers_with_filters(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    await run("list", "--all-providers", "--search", "glm-4", "--include-deprecated")
    names = [line.split()[0] for line in capsys.readouterr().out.splitlines()]
    assert names == ["zai/glm-4-32b-0414-128k", "zai/glm-4.7", "zai-coding-plan/glm-4.7"]


async def test_show_lists_every_thinking_level(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    await run("show", "zai-coding-plan", "glm-5.4")
    out = capsys.readouterr().out
    assert "zai-coding-plan/glm-5.4  GLM-5.4" in out
    assert "  chat-completions  (default):\n" in out
    assert "      medium   → effort: high\n" in out
    assert "      none     → effort: low (glm-5.4 can't turn thinking off; used the lowest effort)\n" in out
    assert "  anthropic-messages:\n    base_url: https://api.z.ai/api/anthropic\n" in out
    assert "      none     → toggle off\n" in out


async def test_show_unconfigured_provider(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    await run("show", "zai", "glm-5.2")
    assert "provider zai is not configured" in capsys.readouterr().out


async def test_stale_snapshot_warns(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    old = datetime.now(UTC) - timedelta(days=10)
    meta = SnapshotMeta(source="x", fetched_at=old, checked_at=old)
    (root / "data" / PACKAGE / META_FILE).write_text(meta.model_dump_json(), encoding="utf-8")
    await run("list")
    assert "[catalog: models.dev was last checked 10 days ago; run `otter model-catalog update`]" in (
        capsys.readouterr().err
    )


async def test_update_prints_changes(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def fake_update(data_dir: Path) -> UpdateSummary:
        assert data_dir == (root / "data" / PACKAGE).resolve()
        return UpdateSummary(source="x", modified=True, fetched_at=datetime(2026, 12, 9, 12, tzinfo=UTC),
                             providers=2, models=3, added=["p/new"], removed=["p/old"], deprecated=["p/aging"])

    monkeypatch.setattr(service, "update", fake_update)
    await run("update")
    assert capsys.readouterr().out == (
        "models.dev fetched 2026-12-09 12:00 UTC: 2 providers, 3 models\n"
        "+ p/new\n- p/old\n! p/aging  (deprecated)\n"
    )

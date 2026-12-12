"""The catalog's utility commands: update, list and show."""

import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from otter_core.config import ConfigError
from otter_core.paths import ROOT_ENV_VAR
from otter_model_catalog import service
from otter_model_catalog.cli import PACKAGE, app
from otter_model_catalog.events import UpdateSummary
from otter_model_catalog.service import META_FILE, SnapshotMeta


@pytest.fixture
def root(references: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A local root with the tracked reference configs and the fixture snapshot."""
    shutil.copytree(data_dir, references / "data" / PACKAGE)
    monkeypatch.setenv(ROOT_ENV_VAR, str(references))
    return references


async def run(*args: str) -> None:
    await app.run_async(list(args), result_action="return_value")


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


async def test_show_with_a_catalog_component(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    await run("show", "zai-coding-plan", "glm-5.4", "--catalog", "model-catalog:catalog:example")
    out = capsys.readouterr().out
    assert "local catalog changes: protocols.anthropic-messages.request.max_tokens" in out
    assert 'max_tokens": 8192' in out


async def test_the_catalog_must_be_a_catalog(root: Path) -> None:
    with pytest.raises(ConfigError, match="--catalog must be a component that builds a Catalog"):
        await run("list", "--catalog", "example:otter")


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
        assert data_dir == root / "data" / PACKAGE
        return UpdateSummary(source="x", modified=True, fetched_at=datetime(2026, 12, 9, 12, tzinfo=UTC),
                             providers=2, models=3, added=["p/new"], removed=["p/old"], deprecated=["p/aging"])

    monkeypatch.setattr(service, "update", fake_update)
    await run("update")
    assert capsys.readouterr().out == (
        "models.dev fetched 2026-12-09 12:00 UTC: 2 providers, 3 models\n"
        "+ p/new\n- p/old\n! p/aging  (deprecated)\n"
    )

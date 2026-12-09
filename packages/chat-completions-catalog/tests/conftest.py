"""Shared fixtures: a catalog data folder holding the trimmed models.dev fixture."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from otter_chat_completions_catalog.service import META_FILE, SNAPSHOT_FILE, SOURCE_URL, SnapshotMeta

FIXTURE = Path(__file__).parent / "fixtures" / "models_dev.json"


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """A data folder as `update` leaves it, checked just now."""
    directory = tmp_path / "data"
    directory.mkdir()
    (directory / SNAPSHOT_FILE).write_bytes(FIXTURE.read_bytes())
    now = datetime.now(UTC)
    meta = SnapshotMeta(source=SOURCE_URL, fetched_at=now, checked_at=now, etag='"fixture"')
    (directory / META_FILE).write_text(meta.model_dump_json(), encoding="utf-8")
    return directory


@pytest.fixture(autouse=True)
def api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZAI_CODING_API_KEY", "sk-test")


@pytest.fixture
def models_dev() -> dict[str, dict[str, object]]:
    """The fixture's models.dev data, to read or to modify for one test."""
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data

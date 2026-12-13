"""Shared fixtures: models.dev data (a trimmed copy of api.json) to build test catalogs from."""

import json
from pathlib import Path
from typing import Any

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "models_dev.json"


@pytest.fixture
def models_dev() -> dict[str, Any]:
    """The fixture's models.dev data, to read or to change for one test."""
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data

"""Workspace-wide test setup, applied to every package's tests."""

import pytest

from otter_core.runs.recorder import RECORD_ENV_VAR


@pytest.fixture(autouse=True)
def _no_run_recording(monkeypatch: pytest.MonkeyPatch) -> None:
    """This repo records command runs by default; tests opt in with monkeypatch.setenv(RECORD_ENV_VAR, "1")."""
    monkeypatch.setenv(RECORD_ENV_VAR, "0")

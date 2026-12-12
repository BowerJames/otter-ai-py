"""Workspace-wide test setup, applied to every package's tests."""

import pytest


@pytest.fixture(autouse=True)
def _no_run_recording(monkeypatch: pytest.MonkeyPatch) -> None:
    """This repo records otter-dev runs by default; tests that run otter-dev record nothing."""
    monkeypatch.setenv("OTTER_DEV_RECORD", "0")

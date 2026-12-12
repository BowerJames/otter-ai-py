"""Workspace-wide test setup, applied to every package's tests."""

from pathlib import Path

import pytest

from otter_core.paths import ACTIONS_DIR, COMPONENTS_DIR
from otter_core.runs.recorder import RECORD_ENV_VAR

PACKAGES = Path(__file__).parent / "packages"


@pytest.fixture(autouse=True)
def _no_run_recording(monkeypatch: pytest.MonkeyPatch) -> None:
    """This repo records runs by default; tests opt in with monkeypatch.setenv(RECORD_ENV_VAR, "1")."""
    monkeypatch.setenv(RECORD_ENV_VAR, "0")


def reference_root(root: Path) -> Path:
    """Lay out every package's tracked reference configs in `root` as a local root would hold
    them: packages/<name>/configs/components/ as components/<name>/, and likewise actions/. So
    `!component scripted-model:fixed-stream:give-up` in a tracked config finds the tracked file."""
    for package in sorted(PACKAGES.iterdir()):
        for kind in (COMPONENTS_DIR, ACTIONS_DIR):
            tracked = package / "configs" / kind
            if tracked.is_dir():
                (root / kind).mkdir(parents=True, exist_ok=True)
                (root / kind / package.name).symlink_to(tracked, target_is_directory=True)
    return root


@pytest.fixture
def references(tmp_path: Path) -> Path:
    """A local root holding every package's tracked reference configs (see reference_root)."""
    return reference_root(tmp_path / "local")

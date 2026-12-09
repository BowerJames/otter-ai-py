import os
from pathlib import Path

import pytest

from otter_core.env import load_local_env
from otter_core.paths import ROOT_ENV_VAR


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path))
    return tmp_path


def test_loads_dotenv_from_the_local_root(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # setenv first so monkeypatch records the variable as absent and removes it afterwards
    monkeypatch.setenv("TEST_DOTENV_KEY", "placeholder")
    monkeypatch.delenv("TEST_DOTENV_KEY")
    (root / ".env").write_text("TEST_DOTENV_KEY=from-file\n", encoding="utf-8")

    assert load_local_env() == root.resolve() / ".env"
    assert os.environ["TEST_DOTENV_KEY"] == "from-file"


def test_existing_environment_wins(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_DOTENV_KEY", "from-shell")
    (root / ".env").write_text("TEST_DOTENV_KEY=from-file\n", encoding="utf-8")

    load_local_env()

    assert os.environ["TEST_DOTENV_KEY"] == "from-shell"


def test_no_dotenv_file(root: Path) -> None:
    assert load_local_env() is None


def test_no_local_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ROOT_ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    assert load_local_env() is None

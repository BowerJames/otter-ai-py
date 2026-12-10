import pytest


@pytest.fixture(autouse=True)
def test_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configs reference ${MODEL_STREAM_TEST_KEY}; give it a value for every test."""
    monkeypatch.setenv("MODEL_STREAM_TEST_KEY", "test-key")

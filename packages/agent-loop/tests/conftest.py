import pytest


@pytest.fixture(autouse=True)
def test_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Model configs in the tests reference ${AGENT_LOOP_TEST_KEY}."""
    monkeypatch.setenv("AGENT_LOOP_TEST_KEY", "test-key")

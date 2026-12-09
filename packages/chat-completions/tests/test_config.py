from pathlib import Path

import pytest

from otter_chat_completions.config import StreamConfig
from otter_core.config import ConfigError, load_config

REFERENCE_CONFIGS = Path(__file__).parents[1] / "configs"

VALID = """
client:
  base_url: https://llm.test/v1
  api_key: ${TEST_LLM_KEY}
request:
  model: test-model
  messages:
    - role: user
      content: hi
"""


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    monkeypatch.setenv("ZAI_CODING_API_KEY", "sk-test")


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "stream.yaml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("path", sorted((REFERENCE_CONFIGS / "stream").iterdir()), ids=lambda p: p.name)
def test_reference_stream_configs_are_valid(path: Path) -> None:
    config = load_config(path, StreamConfig)
    assert config.client.api_key.get_secret_value() == "sk-test"


def test_minimal_config_defaults(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, VALID), StreamConfig)
    assert config.client.timeout == 60
    assert config.client.max_retries == 2
    request = config.request
    assert (request.temperature, request.top_p, request.max_tokens, request.max_completion_tokens) == (
        None,
        None,
        None,
        None,
    )
    assert (request.stop, request.seed, request.stream_options) == (None, None, None)
    assert request.extra_body == {}


def test_extra_body_accepts_nested_json(tmp_path: Path) -> None:
    text = VALID + "  extra_body:\n    thinking:\n      type: enabled\n    tags: [a, 1, true, null]\n"
    config = load_config(write(tmp_path, text), StreamConfig)
    assert config.request.extra_body == {"thinking": {"type": "enabled"}, "tags": ["a", 1, True, None]}


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("role: user", "role: bot", "role"),
        ("content: hi", 'content: ""', "content"),
        ("model: test-model", "model: test-model\n  temperature: 3", "temperature"),
        ("model: test-model", "model: test-model\n  stop: [a, b, c, d, e]", "stop"),
        ("model: test-model", "model: test-model\n  max_tokens: 0", "max_tokens"),
        ("model: test-model", "model: test-model\n  n: 2", "Extra inputs are not permitted"),
        ("base_url: https://llm.test/v1", "base_url: not a url", "base_url"),
        ("api_key: ${TEST_LLM_KEY}", "api_key: sk-literal", "must reference an environment variable"),
        ("base_url: https://llm.test/v1", "base_url: https://llm.test/v1\n  timeout: 0", "timeout"),
    ],
)
def test_invalid_configs_are_rejected(tmp_path: Path, old: str, new: str, message: str) -> None:
    assert old in VALID
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, VALID.replace(old, new)), StreamConfig)


def test_empty_messages_are_rejected(tmp_path: Path) -> None:
    text = VALID.split("  messages:")[0] + "  messages: []\n"
    with pytest.raises(ConfigError, match="messages"):
        load_config(write(tmp_path, text), StreamConfig)

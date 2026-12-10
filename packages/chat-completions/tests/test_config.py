from pathlib import Path

import pytest

from otter_chat_completions.config import AssistantMessage, StreamConfig, ToolMessage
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


@pytest.mark.parametrize("path", sorted((REFERENCE_CONFIGS / "commands" / "stream").iterdir()), ids=lambda p: p.name)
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


TOOL_CONVERSATION = """
client:
  base_url: https://llm.test/v1
  api_key: ${TEST_LLM_KEY}
request:
  model: test-model
  messages:
    - role: user
      content: Weather in Paris?
    - role: assistant
      tool_calls:
        - id: call_1
          function:
            name: get_weather
            arguments: {city: Paris}
    - role: tool
      tool_call_id: call_1
      content: 14°C, light rain
  tools:
    - function:
        name: get_weather
        parameters: {type: object, properties: {city: {type: string}}}
  tool_choice: auto
"""


def test_tool_conversation_loads(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, TOOL_CONVERSATION), StreamConfig)
    request = config.request
    assistant, tool = request.messages[1], request.messages[2]
    assert isinstance(assistant, AssistantMessage)
    assert assistant.content is None
    assert assistant.tool_calls is not None
    assert assistant.tool_calls[0].type == "function"
    assert assistant.tool_calls[0].function.arguments == {"city": "Paris"}
    assert isinstance(tool, ToolMessage)
    assert request.tools is not None
    assert request.tools[0].type == "function"
    assert request.tools[0].function.description is None
    assert request.tool_choice == "auto"


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("tool_call_id: call_1", "tool_call_id: call_2", "'call_2' does not match any tool call"),
        ("    - role: assistant\n      tool_calls:", "    - role: assistant\n      tool_calls: []\n      x:", "tool_calls"),
        ("  tool_choice: auto", "  tool_choice: sometimes", "tool_choice"),
        ("        name: get_weather\n        parameters", "        name: get weather\n        parameters", "name"),
        (
            "  tool_choice: auto",
            "    - function: {name: get_weather}\n  tool_choice: auto",
            "tool names must be unique; repeated: get_weather",
        ),
        ("      content: 14°C, light rain", "", "content"),
        ("          function:", "          type: custom\n          function:", "type"),
    ],
)
def test_invalid_tool_configs_are_rejected(tmp_path: Path, old: str, new: str, message: str) -> None:
    assert old in TOOL_CONVERSATION
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, TOOL_CONVERSATION.replace(old, new)), StreamConfig)


def test_assistant_message_needs_content_or_tool_calls(tmp_path: Path) -> None:
    text = VALID + "    - role: assistant\n"
    with pytest.raises(ConfigError, match="needs content, tool_calls, or both"):
        load_config(write(tmp_path, text), StreamConfig)


def test_tool_result_before_its_call_is_rejected(tmp_path: Path) -> None:
    text = VALID + "    - role: tool\n      tool_call_id: call_1\n      content: early\n"
    with pytest.raises(ConfigError, match="earlier assistant message"):
        load_config(write(tmp_path, text), StreamConfig)


def test_repeated_tool_call_ids_are_rejected(tmp_path: Path) -> None:
    call = "        - id: call_1\n          function: {name: f}\n"
    text = VALID + "    - role: assistant\n      tool_calls:\n" + call + call
    with pytest.raises(ConfigError, match="'call_1' is used twice"):
        load_config(write(tmp_path, text), StreamConfig)


def test_reasoning_fields_load(tmp_path: Path) -> None:
    text = TOOL_CONVERSATION.replace(
        "    - role: assistant\n", "    - role: assistant\n      reasoning_content: Need Paris weather.\n"
    ).replace("            arguments: {city: Paris}", "            arguments: '{\"city\":\"Paris\"}'")
    text += "  reasoning_effort: max\n"
    config = load_config(write(tmp_path, text), StreamConfig)
    assistant = config.request.messages[1]
    assert isinstance(assistant, AssistantMessage)
    assert assistant.reasoning_content == "Need Paris weather."
    assert assistant.tool_calls is not None
    assert assistant.tool_calls[0].function.arguments == '{"city":"Paris"}'
    assert config.request.reasoning_effort == "max"


@pytest.mark.parametrize(
    ("addition", "message"),
    [
        ("  reasoning_effort: extreme\n", "reasoning_effort"),
        ("  reasoning_effort: 3\n", "reasoning_effort"),
    ],
)
def test_invalid_reasoning_effort_is_rejected(tmp_path: Path, addition: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, VALID + addition), StreamConfig)


def test_empty_reasoning_content_is_rejected(tmp_path: Path) -> None:
    text = VALID + "    - role: assistant\n      reasoning_content: ''\n      content: hi\n"
    with pytest.raises(ConfigError, match="reasoning_content"):
        load_config(write(tmp_path, text), StreamConfig)

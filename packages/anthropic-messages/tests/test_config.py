from pathlib import Path
from typing import Any

import pytest
import yaml

from otter_anthropic_messages.config import AssistantMessage, RequestConfig, StreamConfig, UserMessage
from otter_core.config import ConfigError, load_config

REFERENCE_CONFIGS = Path(__file__).parents[1] / "configs" / "commands" / "stream"

CALL = {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Paris"}}
RESULT = {"type": "tool_result", "tool_use_id": "call_1", "content": "14 °C"}
WEATHER = {"name": "get_weather", "input_schema": {"type": "object"}}


def request(**fields: Any) -> dict[str, Any]:
    return {"model": "m", "max_tokens": 4096, "messages": [{"role": "user", "content": "hi"}], **fields}


def write(tmp_path: Path, request_fields: dict[str, Any]) -> Path:
    path = tmp_path / "config.yaml"
    config = {"client": {"base_url": "https://llm.test", "api_key": "${TEST_KEY}"}, "request": request_fields}
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def test_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_KEY", "sk-test")
    monkeypatch.setenv("ZAI_CODING_API_KEY", "sk-test")


@pytest.mark.parametrize("path", sorted(REFERENCE_CONFIGS.iterdir()), ids=lambda p: p.name)
def test_reference_configs_are_valid(path: Path) -> None:
    load_config(path, StreamConfig)


def test_minimal_config(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, request()), StreamConfig)
    assert config.client.api_key.get_secret_value() == "sk-test"
    message = config.request.messages[0]
    assert isinstance(message, UserMessage) and message.content == "hi"
    assert config.request.system is None and config.request.cache_control is None


def test_a_conversation_with_tool_calls_and_thinking(tmp_path: Path) -> None:
    messages = [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "", "signature": "sig"}, CALL]},
        {"role": "user", "content": [{**RESULT, "is_error": True}, {"type": "text", "text": "and now?"}]},
        {"role": "assistant", "content": "Prefilled start"},
    ]
    config = load_config(write(tmp_path, request(messages=messages, tools=[WEATHER])), StreamConfig)
    assistant = config.request.messages[1]
    assert isinstance(assistant, AssistantMessage)
    assert [block.type for block in assistant.blocks()] == ["thinking", "tool_use"]


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        (request(temperature=0.5), "Extra inputs are not permitted"),
        (request(messages=[{"role": "system", "content": "x"}]), "does not match any of the expected tags"),
        (request(messages=[{"role": "user", "content": [{"type": "thinking", "thinking": "x", "signature": "s"}]}]),
         "does not match any of the expected tags"),
        (request(messages=[{"role": "user", "content": [{"type": "image", "source": {}}]}]),
         "does not match any of the expected tags"),
        (request(messages=[{"role": "user", "content": []}]), "at least 1"),
        (request(messages=[{"role": "user", "content": [RESULT]}]), "which the assistant message just before did not call"),
        (request(messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": [CALL]},
                           {"role": "user", "content": [{"type": "text", "text": "x"}, RESULT]}]),
         "tool_result blocks must come before any text"),
        (request(messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": [CALL]},
                           {"role": "user", "content": "no results"}]),
         "no tool_result for tool call 'call_1'"),
        (request(messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": [CALL]},
                           {"role": "assistant", "content": "again"}]),
         "have no tool_result in between"),
        (request(messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": [CALL]},
                           {"role": "user", "content": [RESULT]}, {"role": "assistant", "content": [CALL]}]),
         "tool_use id 'call_1' is used twice"),
        (request(tools=[WEATHER, WEATHER]), "tool names must be unique; repeated: get_weather"),
        (request(tools=[WEATHER], tool_choice={"type": "tool", "name": "other"}), "'other', which is not in tools"),
        (request(tools=[{**WEATHER, "name": "bad name"}]), "pattern"),
        (request(thinking={"type": "enabled", "budget_tokens": 512}), "greater than or equal to 1024"),
        (request(max_tokens=2048, thinking={"type": "enabled", "budget_tokens": 2048}),
         "budget_tokens must be less than max_tokens"),
        (request(thinking={"type": "sometimes"}), "does not match any of the expected tags"),
    ],
)
def test_invalid_configs_are_rejected(tmp_path: Path, fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, fields), StreamConfig)


def test_a_literal_api_key_is_rejected_without_echoing_it(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"client": {"base_url": "https://llm.test", "api_key": "sk-literal"}, "request": request()}))
    with pytest.raises(ConfigError, match="api_key") as caught:
        load_config(path, StreamConfig)
    assert "sk-literal" not in str(caught.value)


# --- prompt-cache breakpoints ----------------------------------------------------------------

FIVE = {"type": "ephemeral"}
HOUR = {"type": "ephemeral", "ttl": "1h"}


def cached(*, tools: dict[str, Any] | None = None, system: dict[str, Any] | None = None,
           last: dict[str, Any] | None = None, top: dict[str, Any] | None = None) -> RequestConfig:
    text: dict[str, Any] = {"type": "text", "text": "hi", **({"cache_control": last} if last else {})}
    return RequestConfig.model_validate(
        request(
            tools=[{**WEATHER, **({"cache_control": tools} if tools else {})}],
            system=[{"type": "text", "text": "Be brief.", **({"cache_control": system} if system else {})}],
            messages=[{"role": "user", "content": [text]}],
            **({"cache_control": top} if top else {}),
        )
    )


def test_breakpoints_with_longer_ttls_first_are_accepted() -> None:
    config = cached(tools=HOUR, system=HOUR, last=FIVE, top=FIVE)
    assert config.cache_control is not None and config.cache_control.lifetime == "5m"
    cached(system=HOUR, top=HOUR)


@pytest.mark.parametrize(
    ("markers", "message"),
    [
        ({"system": FIVE, "top": HOUR}, "cache_control: a 1h cache breakpoint cannot come after the 5m one at system\\[0\\]"),
        ({"tools": FIVE, "system": HOUR}, "system\\[0\\]: a 1h cache breakpoint cannot come after the 5m one at tools\\[0\\]"),
        ({"last": HOUR, "top": FIVE}, "the last block's cache_control TTL differs"),
    ],
)
def test_breakpoint_ordering_rules(markers: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        cached(**markers)


def test_at_most_four_breakpoints() -> None:
    blocks = [{"type": "text", "text": f"part {n}", "cache_control": FIVE} for n in range(4)]
    RequestConfig.model_validate(request(system=blocks))
    with pytest.raises(ValueError, match="5 cache breakpoints; a request may have at most 4"):
        RequestConfig.model_validate(request(system=blocks, cache_control=FIVE))

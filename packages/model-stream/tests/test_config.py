from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from otter_anthropic_messages.config import StreamConfig as AnthropicStreamConfig
from otter_chat_completions.config import StreamConfig as ChatStreamConfig
from otter_core.config import load_config
from otter_model_stream.config import ModelConfig, StreamConfig
from otter_model_stream.service import ModelStreamError, prepare

CONFIGS = Path(__file__).parents[1] / "configs" / "commands" / "stream"
COMPONENTS = Path(__file__).parents[1] / "configs" / "components" / "model"
CLIENT = {"base_url": "https://llm.test", "api_key": "${MODEL_STREAM_TEST_KEY}"}
CALL = {"type": "tool_call", "id": "c1", "name": "get_weather", "arguments": {"city": "Paris"}}


MODEL_KEYS = {"protocol", "client", "request", "caching"}


def config(protocol: str = "chat-completions", **fields: Any) -> StreamConfig:
    """A stream config; `protocol`, `client`, `request` and `caching` go into its inline model."""
    request = {"model": "m"} if protocol == "chat-completions" else {"model": "m", "max_tokens": 4000}
    model = {"protocol": protocol, "client": CLIENT, "request": request}
    model |= {key: value for key, value in fields.items() if key in MODEL_KEYS}
    rest = {key: value for key, value in fields.items() if key not in MODEL_KEYS}
    return StreamConfig.model_validate({"model": model, "messages": [{"role": "user", "content": "hi"}], **rest})


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.name)
def test_reference_configs_load_and_prepare(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tracked stream configs name tracked model components, or write their model inline."""
    monkeypatch.setenv("ZAI_CODING_API_KEY", "test-key")
    loaded = load_config(path, StreamConfig)
    if isinstance(loaded.model, str):
        loaded = loaded.model_copy(update={"model": load_config(COMPONENTS / f"{loaded.model}.yaml", ModelConfig)})
    prepared = prepare(loaded)
    assert isinstance(prepared, ChatStreamConfig | AnthropicStreamConfig)


def test_model_is_a_reference_or_inline_settings() -> None:
    by_name = StreamConfig.model_validate({"model": "glm-chat", "messages": [{"role": "user", "content": "hi"}]})
    assert by_name.model == "glm-chat"
    assert isinstance(config().model, ModelConfig)
    with pytest.raises(ModelStreamError, match="'glm-chat' is a reference; load the component it names first"):
        prepare(by_name)
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        StreamConfig.model_validate({"protocol": "chat-completions", "model": "x", "messages": []})


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"messages": []}, "give a system_message, messages, or both"),
        ({"caching": {"system": "1h"}}, "caching applies to anthropic-messages only"),
        ({"tools": [{"name": "a"}, {"name": "a"}]}, "tool names must be unique; repeated: a"),
        (
            {"messages": [{"role": "user", "content": "q"}, {"role": "tool", "tool_call_id": "x", "content": "r"}]},
            "does not answer a tool call",
        ),
        (
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": [CALL]},
                          {"role": "user", "content": "again"}]},
            "no tool message for tool call 'c1'",
        ),
        (
            {"messages": [{"role": "assistant", "content": [CALL]},
                          {"role": "tool", "tool_call_id": "c1", "content": "r"},
                          {"role": "assistant", "content": [CALL]}]},
            "tool call id 'c1' is used twice",
        ),
        (
            {"messages": [{"role": "assistant", "content": [{"type": "reasoning", "text": "t", "signature": "s"}]}]},
            "must say which protocol produced it",
        ),
    ],
)
def test_invalid_conversations_are_rejected(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        config(**fields)


def test_an_unanswered_call_in_the_last_message_is_allowed() -> None:
    loaded = config(messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": [CALL]}])
    assert len(loaded.messages) == 2


@pytest.mark.parametrize(
    ("protocol", "key"),
    [("chat-completions", "messages"), ("chat-completions", "tools"),
     ("anthropic-messages", "system"), ("anthropic-messages", "cache_control")],
)
def test_conversation_keys_in_request_are_refused(protocol: str, key: str) -> None:
    loaded = config(protocol)
    assert isinstance(loaded.model, ModelConfig)
    settings = loaded.model.model_copy(update={"request": {**loaded.model.request, key: []}})
    bad = loaded.model_copy(update={"model": settings})
    with pytest.raises(ModelStreamError, match=f"request sets {key}"):
        prepare(bad)


def test_protocol_settings_are_checked_by_the_protocol_package() -> None:
    with pytest.raises(ModelStreamError, match="the anthropic-messages settings are invalid") as caught:
        prepare(config("anthropic-messages", request={"model": "m"}))  # max_tokens is required there
    assert "max_tokens" in str(caught.value)


def test_chat_conversion() -> None:
    prepared = prepare(
        config(
            system_message="Be brief.",
            tools=[{"name": "get_weather", "description": "Weather.", "parameters": {"type": "object"}}],
            messages=[
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": [
                    {"type": "reasoning", "text": "plain", "protocol": "chat-completions"},
                    {"type": "reasoning", "text": "signed", "protocol": "anthropic-messages", "signature": "sig"},
                    {"type": "text", "text": "Checking."},
                    {**CALL, "arguments": '{"city":"Paris"}'},
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "14 C", "is_error": True},
            ],
        )
    )
    assert isinstance(prepared, ChatStreamConfig)
    sent = prepared.request.model_dump(mode="json", exclude_none=True)
    assert [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "tool"]
    assistant = sent["messages"][2]
    assert assistant["reasoning_content"] == "plain"  # signed reasoning belongs to another protocol
    assert assistant["content"] == "Checking."
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"city":"Paris"}'
    assert sent["messages"][3]["content"] == "Error: 14 C"
    assert sent["tools"][0]["function"]["name"] == "get_weather"


def test_anthropic_conversion_groups_results_and_places_cache_markers() -> None:
    prepared = prepare(
        config(
            "anthropic-messages",
            system_message="Be brief.",
            caching={"system": "1h", "conversation": "1h"},
            tools=[{"name": "get_weather"}],
            messages=[
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": [
                    {"type": "reasoning", "text": "plain", "protocol": "chat-completions"},
                    {"type": "reasoning", "text": "signed", "protocol": "anthropic-messages", "signature": "sig"},
                    {"type": "reasoning", "protocol": "anthropic-messages", "encrypted": "blob"},
                    CALL,
                    {**CALL, "id": "c2", "arguments": '{"city": "Tokyo"}'},
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "14 C"},
                {"role": "tool", "tool_call_id": "c2", "content": "22 C", "is_error": False},
            ],
        )
    )
    assert isinstance(prepared, AnthropicStreamConfig)
    sent = prepared.request.model_dump(mode="json", exclude_none=True)
    assert sent["system"] == [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
    assert sent["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert sent["tools"][0]["input_schema"] == {"type": "object", "properties": {}}
    assistant, results = sent["messages"][1], sent["messages"][2]
    assert [b["type"] for b in assistant["content"]] == ["thinking", "redacted_thinking", "tool_use", "tool_use"]
    assert assistant["content"][3]["input"] == {"city": "Tokyo"}
    assert results["role"] == "user"
    assert [b["tool_use_id"] for b in results["content"]] == ["c1", "c2"]


def test_anthropic_system_marker_goes_on_the_last_tool_without_a_system_message() -> None:
    prepared = prepare(config("anthropic-messages", caching={"system": "5m"}, tools=[{"name": "a"}, {"name": "b"}]))
    assert isinstance(prepared, AnthropicStreamConfig)
    tools = prepared.request.model_dump(mode="json", exclude_none=True)["tools"]
    assert "cache_control" not in tools[0]
    assert tools[1]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}


def test_assistant_message_with_only_foreign_reasoning_is_dropped_for_anthropic() -> None:
    prepared = prepare(
        config(
            "anthropic-messages",
            messages=[
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": [{"type": "reasoning", "text": "r", "protocol": "chat-completions"}]},
                {"role": "user", "content": "again"},
            ],
        )
    )
    sent = prepared.request.model_dump(mode="json", exclude_none=True)
    assert [m["role"] for m in sent["messages"]] == ["user", "user"]


@pytest.mark.parametrize(("arguments", "message"), [("{oops", "not valid JSON"), ("[1]", "must be a JSON object")])
def test_raw_arguments_must_be_a_json_object_for_anthropic(arguments: str, message: str) -> None:
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": [{**CALL, "arguments": arguments}]}]
    with pytest.raises(ModelStreamError, match=message):
        prepare(config("anthropic-messages", messages=messages))

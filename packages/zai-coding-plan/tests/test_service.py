import logging
from pathlib import Path
from typing import Any

import pytest
from pydantic import HttpUrl, JsonValue, SecretStr

import otter_zai_coding_plan.service as service
from otter_anthropic_messages.service import AnthropicMessagesModel
from otter_chat_completions.service import ChatCompletionsModel
from otter_models_dev.service import ModelsDev
from otter_zai_coding_plan.config import THINKING_LEVELS, ThinkingLevel
from otter_zai_coding_plan.service import ZAI_CHAT, ZaiCodingPlan, ZaiCodingPlanError, zai_coding_plan

KEY = SecretStr("stand-in-key")


@pytest.fixture
def zai() -> ZaiCodingPlan:
    return zai_coding_plan()


def chat(made: object) -> ChatCompletionsModel:
    assert isinstance(made, ChatCompletionsModel)
    return made


def messages(made: object) -> AnthropicMessagesModel:
    assert isinstance(made, AnthropicMessagesModel)
    return made


def settings(made: object) -> dict[str, Any]:
    """The request settings the model sends on every call."""
    assert isinstance(made, ChatCompletionsModel | AnthropicMessagesModel)
    return made._settings


# --- models ------------------------------------------------------------------------------------


def test_the_models_come_from_models_dev_s_copy(zai: ZaiCodingPlan) -> None:
    listed = zai.chat_models()
    assert [model.id for model in listed] == ["glm-5.3", "glm-5.3-flash", "glm-5.4"]
    assert listed[-1].model_dump() == {
        "provider": "zai-coding-plan",
        "id": "glm-5.4",
        "name": "GLM-5.4",
        "protocols": ["chat-completions", "anthropic-messages"],
        "reasoning": True,
        "efforts": ["low", "high", "max"],
        "tool_call": True,
        "context": 1_000_000,
        "output": 131_072,
    }


def test_a_copy_without_the_plan_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copy = tmp_path / "models-dev.json"
    copy.write_text('{"openai": {"models": {}}}')
    monkeypatch.setattr(service, "models_dev", lambda: ModelsDev(copy, "https://models.dev/api.json"))
    with pytest.raises(ZaiCodingPlanError, match="^models-dev's copy has no zai-coding-plan: update it"):
        zai_coding_plan()


def test_a_copy_in_a_shape_the_package_doesn_t_read_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copy = tmp_path / "models-dev.json"
    copy.write_text('{"zai-coding-plan": {"api": "https://x", "models": {"m": {"id": "m", "name": "M", "limit": {}}}}}')
    monkeypatch.setattr(service, "models_dev", lambda: ModelsDev(copy, "https://models.dev/api.json"))
    with pytest.raises(ZaiCodingPlanError, match="^models-dev's zai-coding-plan isn't what this package reads"):
        zai_coding_plan()


# --- what each protocol is sent ---------------------------------------------------------------


def test_chat_completions_gets_z_ai_s_settings_endpoint_origin_and_dialect(zai: ZaiCodingPlan) -> None:
    made = chat(zai.chat_model("glm-5.4", protocol="chat-completions", api_key=KEY))
    assert made._settings == {
        "model": "glm-5.4",
        "max_tokens": 4096,
        "stream_options": {"include_usage": True},
        "tool_stream": True,
    }
    assert made._origin == "zai-coding-plan/chat-completions"
    assert made._dialect is ZAI_CHAT
    client = made._transport._client
    assert made._transport.base_url == "https://api.z.ai/api/coding/paas/v4"
    assert (client.api_key, client.timeout, client.max_retries) == ("stand-in-key", 120, 2)


def test_anthropic_messages_gets_z_ai_s_settings_endpoint_and_origin(zai: ZaiCodingPlan) -> None:
    made = messages(zai.chat_model("glm-5.4", protocol="anthropic-messages", api_key=KEY))
    assert made._settings == {"model": "glm-5.4", "max_tokens": 4096, "cache_control": {"type": "ephemeral", "ttl": "1h"}}
    assert made._origin == "zai-coding-plan/anthropic-messages"
    client = made._transport._client
    assert made._transport.base_url == "https://api.z.ai/api/anthropic"
    assert (client.api_key, client.timeout, client.max_retries) == ("stand-in-key", 120, 2)


def test_base_urls_point_a_protocol_elsewhere() -> None:
    zai = zai_coding_plan(base_urls={"anthropic-messages": HttpUrl("http://127.0.0.1:9/")})
    assert messages(zai.chat_model("glm-5.4", protocol="anthropic-messages", api_key=KEY))._transport.base_url == "http://127.0.0.1:9/"
    assert chat(zai.chat_model("glm-5.4", protocol="chat-completions", api_key=KEY))._transport.base_url == (
        "https://api.z.ai/api/coding/paas/v4"
    )


def test_z_ai_s_chat_dialect_reads_and_writes_reasoning_content() -> None:
    assert ZAI_CHAT.read_reasoning({"content": None, "reasoning_content": "Think."}) == "Think."
    assert ZAI_CHAT.read_reasoning({"content": "x"}) is None
    assert ZAI_CHAT.read_reasoning({"reasoning_content": ""}) is None
    assert ZAI_CHAT.read_reasoning({"reasoning_content": 5}) is None
    assert ZAI_CHAT.write_reasoning("Think.") == {"reasoning_content": "Think."}


@pytest.mark.parametrize(
    ("level", "effort"),
    [("none", "low"), ("minimal", "low"), ("low", "low"), ("medium", "high"), ("high", "high"), ("xhigh", "max"), ("max", "max")],
)
def test_chat_completions_sends_the_nearest_effort(zai: ZaiCodingPlan, level: ThinkingLevel, effort: str) -> None:
    assert settings(zai.chat_model("glm-5.4", protocol="chat-completions", api_key=KEY, thinking=level))["reasoning_effort"] == effort


@pytest.mark.parametrize(
    ("level", "thinking"),
    [
        ("none", {"type": "disabled"}),
        ("minimal", {"type": "enabled", "budget_tokens": 1024}),
        ("low", {"type": "enabled", "budget_tokens": 2048}),
        ("medium", {"type": "enabled", "budget_tokens": 4095}),
        ("high", {"type": "enabled", "budget_tokens": 4095}),
        ("xhigh", {"type": "enabled", "budget_tokens": 4095}),
        ("max", {"type": "enabled", "budget_tokens": 4095}),
    ],
)
def test_anthropic_messages_turns_thinking_on_or_off_with_a_budget(
    zai: ZaiCodingPlan, level: ThinkingLevel, thinking: dict[str, JsonValue]
) -> None:
    assert settings(zai.chat_model("glm-5.4", protocol="anthropic-messages", api_key=KEY, thinking=level))["thinking"] == thinking


def test_what_a_level_became_is_logged(zai: ZaiCodingPlan, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="otter_zai_coding_plan"):
        zai.chat_model("glm-5.4", protocol="chat-completions", api_key=KEY, thinking="none")
        zai.chat_model("glm-5.4", protocol="anthropic-messages", api_key=KEY, thinking="high")
        zai.chat_model("glm-5.4", protocol="chat-completions", api_key=KEY)
    assert caplog.messages == [
        "zai-coding-plan: glm-5.4 over chat-completions, thinking none: reasoning_effort low "
        "(glm-5.4 can't turn thinking off; used the lowest effort)",
        "zai-coding-plan: glm-5.4 over anthropic-messages, thinking high: on, budget 4095 "
        "(16384 lowered below max_tokens 4096)",
        "zai-coding-plan: glm-5.4 over chat-completions, no thinking settings",
    ]
    assert "stand-in-key" not in caplog.text


# --- overrides ----------------------------------------------------------------------------------


def test_overrides_are_request_fields_applied_last_with_objects_merged(zai: ZaiCodingPlan) -> None:
    overrides: dict[str, JsonValue] = {
        "max_tokens": 1000,
        "temperature": 0.2,
        "tool_stream": False,
        "stream_options": {"x_vendor": 1},
        "prompt_cache_key": "k-1",
    }
    found = settings(zai.chat_model("glm-5.4", protocol="chat-completions", api_key=KEY, thinking="low", overrides=overrides))
    assert found == {
        "model": "glm-5.4",
        "max_tokens": 1000,
        "stream_options": {"include_usage": True, "x_vendor": 1},
        "tool_stream": False,
        "reasoning_effort": "low",
        "temperature": 0.2,
        "prompt_cache_key": "k-1",
    }


def test_the_budget_follows_the_max_tokens_sent(zai: ZaiCodingPlan) -> None:
    found = settings(zai.chat_model("glm-5.4", protocol="anthropic-messages", api_key=KEY, thinking="high", overrides={"max_tokens": 32768}))
    assert found["max_tokens"] == 32768
    assert found["thinking"] == {"type": "enabled", "budget_tokens": 16384}


def test_an_override_of_the_thinking_field_replaces_the_level_s(zai: ZaiCodingPlan, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="otter_zai_coding_plan"):
        made = zai.chat_model("glm-5.4", protocol="anthropic-messages", api_key=KEY, thinking="low", overrides={"thinking": {"type": "disabled"}})
    assert settings(made)["thinking"] == {"type": "disabled"}  # not merged into the level's budget
    assert caplog.messages[-1].endswith("thinking low: on, budget 2048, replaced by the overrides' thinking")


def test_overrides_are_not_changed(zai: ZaiCodingPlan) -> None:
    overrides: dict[str, JsonValue] = {"stream_options": {"x": 1}}
    found = settings(zai.chat_model("glm-5.4", protocol="chat-completions", api_key=KEY, overrides=overrides))
    assert overrides == {"stream_options": {"x": 1}}
    assert found["stream_options"] == {"include_usage": True, "x": 1}


# --- what it refuses ----------------------------------------------------------------------------


def test_an_unknown_model_is_refused_with_a_suggestion(zai: ZaiCodingPlan) -> None:
    with pytest.raises(ZaiCodingPlanError) as raised:
        zai.chat_model("glm-5.5", protocol="chat-completions", api_key=KEY)
    assert str(raised.value) == (
        "zai-coding-plan has no model 'glm-5.5'; did you mean 'glm-5.4'? It has glm-5.3, glm-5.3-flash, glm-5.4"
    )


@pytest.mark.parametrize("protocol", ["responses", "openai-responses"])
def test_a_protocol_z_ai_doesnt_speak_is_refused(zai: ZaiCodingPlan, protocol: str) -> None:
    with pytest.raises(ZaiCodingPlanError, match=f"^zai-coding-plan speaks chat-completions or anthropic-messages, not '{protocol}'$"):
        zai.chat_model("glm-5.4", protocol=protocol, api_key=KEY)


def test_an_unknown_thinking_level_is_refused(zai: ZaiCodingPlan) -> None:
    levels = ", ".join(THINKING_LEVELS)
    with pytest.raises(ZaiCodingPlanError, match=f"^thinking must be one of {levels}, not 'extreme'$"):
        zai.chat_model("glm-5.4", protocol="chat-completions", api_key=KEY, thinking="extreme")  # type: ignore[arg-type]


def test_overrides_can_t_set_the_model_the_key_or_the_endpoint(zai: ZaiCodingPlan) -> None:
    with pytest.raises(ZaiCodingPlanError, match=r"^overrides can't set api_key or model or base_url: .*base_urls"):
        zai.chat_model("glm-5.4", protocol="chat-completions", api_key=KEY, overrides={"model": "x", "api_key": "x", "base_url": "x"})


def test_a_field_the_protocol_gives_from_the_call_is_refused(zai: ZaiCodingPlan) -> None:
    with pytest.raises(ZaiCodingPlanError, match="^glm-5.4 over chat-completions: settings can't set messages: the call gives them$"):
        zai.chat_model("glm-5.4", protocol="chat-completions", api_key=KEY, overrides={"messages": []})

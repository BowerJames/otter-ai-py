import logging
from pathlib import Path
from typing import Any

import pytest
from pydantic import JsonValue, SecretStr

import otter_zai_coding_plan.service as service
from otter_models_dev.service import ModelsDev
from otter_zai_coding_plan.config import THINKING_LEVELS, ThinkingLevel
from otter_zai_coding_plan.service import ZaiCodingPlan, ZaiCodingPlanError, zai_coding_plan

KEY = SecretStr("stand-in-key")


class Captured:
    """Stands in for both protocol streamers and the neutral wrapper, keeping what was asked."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def streamer(self, protocol: str) -> Any:
        def make(**arguments: Any) -> str:
            self.calls.append((protocol, arguments))
            return f"{protocol} streamer"

        return make


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> Captured:
    seen = Captured()
    monkeypatch.setattr(service, "chat_completions_streamer", seen.streamer("chat-completions"))
    monkeypatch.setattr(service, "anthropic_messages_streamer", seen.streamer("anthropic-messages"))
    monkeypatch.setattr(service, "neutral_streamer", lambda streamer: f"neutral({streamer})")
    return seen


@pytest.fixture
def zai() -> ZaiCodingPlan:
    return zai_coding_plan()


def sent(captured: Captured) -> dict[str, Any]:
    """The arguments of the last streamer made, the key shown as its value."""
    arguments = dict(captured.calls[-1][1])
    arguments["api_key"] = arguments["api_key"].get_secret_value()
    return arguments


# --- models ------------------------------------------------------------------------------------


def test_the_models_come_from_models_dev_s_copy(zai: ZaiCodingPlan) -> None:
    listed = zai.models()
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


def test_chat_completions_gets_z_ai_s_settings_and_endpoint(zai: ZaiCodingPlan, captured: Captured) -> None:
    made: object = zai.model("glm-5.4", protocol="chat-completions", api_key=KEY)
    assert made == "neutral(chat-completions streamer)"  # the stand-ins
    assert sent(captured) == {
        "api_key": "stand-in-key",
        "model": "glm-5.4",
        "base_url": "https://api.z.ai/api/coding/paas/v4",
        "timeout": 120,
        "max_retries": 2,
        "max_tokens": 4096,
        "stream_options": {"include_usage": True},
        "extra_body": {"tool_stream": True},
    }


def test_anthropic_messages_gets_z_ai_s_settings_and_endpoint(zai: ZaiCodingPlan, captured: Captured) -> None:
    zai.model("glm-5.4", protocol="anthropic-messages", api_key=KEY)
    assert sent(captured) == {
        "api_key": "stand-in-key",
        "model": "glm-5.4",
        "base_url": "https://api.z.ai/api/anthropic",
        "timeout": 120,
        "max_retries": 2,
        "max_tokens": 4096,
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
    }


@pytest.mark.parametrize(
    ("level", "effort"),
    [("none", "low"), ("minimal", "low"), ("low", "low"), ("medium", "high"), ("high", "high"), ("xhigh", "max"), ("max", "max")],
)
def test_chat_completions_sends_the_nearest_effort(
    zai: ZaiCodingPlan, captured: Captured, level: ThinkingLevel, effort: str
) -> None:
    zai.model("glm-5.4", protocol="chat-completions", api_key=KEY, thinking=level)
    assert sent(captured)["reasoning_effort"] == effort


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
    zai: ZaiCodingPlan, captured: Captured, level: ThinkingLevel, thinking: dict[str, JsonValue]
) -> None:
    zai.model("glm-5.4", protocol="anthropic-messages", api_key=KEY, thinking=level)
    assert sent(captured)["thinking"] == thinking


def test_what_a_level_became_is_logged(zai: ZaiCodingPlan, captured: Captured, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="otter_zai_coding_plan"):
        zai.model("glm-5.4", protocol="chat-completions", api_key=KEY, thinking="none")
        zai.model("glm-5.4", protocol="anthropic-messages", api_key=KEY, thinking="high")
        zai.model("glm-5.4", protocol="chat-completions", api_key=KEY)
    assert caplog.messages == [
        "zai-coding-plan: glm-5.4 over chat-completions, thinking none: reasoning_effort low "
        "(glm-5.4 can't turn thinking off; used the lowest effort)",
        "zai-coding-plan: glm-5.4 over anthropic-messages, thinking high: on, budget 4095 "
        "(16384 lowered below max_tokens 4096)",
        "zai-coding-plan: glm-5.4 over chat-completions, no thinking settings",
    ]
    assert "stand-in-key" not in caplog.text


# --- overrides ----------------------------------------------------------------------------------


def test_overrides_apply_last_with_objects_merged(zai: ZaiCodingPlan, captured: Captured) -> None:
    overrides: dict[str, JsonValue] = {
        "base_url": "http://127.0.0.1:9",
        "max_tokens": 1000,
        "temperature": 0.2,
        "extra_body": {"tool_stream": False},
    }
    zai.model("glm-5.4", protocol="chat-completions", api_key=KEY, thinking="low", overrides=overrides)
    arguments = sent(captured)
    assert arguments["base_url"] == "http://127.0.0.1:9"
    assert arguments["max_tokens"] == 1000
    assert arguments["temperature"] == 0.2
    assert arguments["extra_body"] == {"tool_stream": False}
    assert arguments["stream_options"] == {"include_usage": True}
    assert arguments["reasoning_effort"] == "low"


def test_the_budget_follows_the_max_tokens_sent(zai: ZaiCodingPlan, captured: Captured) -> None:
    zai.model("glm-5.4", protocol="anthropic-messages", api_key=KEY, thinking="high", overrides={"max_tokens": 32768})
    arguments = sent(captured)
    assert arguments["max_tokens"] == 32768
    assert arguments["thinking"] == {"type": "enabled", "budget_tokens": 16384}


def test_an_override_of_the_thinking_argument_replaces_the_level_s(
    zai: ZaiCodingPlan, captured: Captured, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="otter_zai_coding_plan"):
        zai.model("glm-5.4", protocol="anthropic-messages", api_key=KEY, thinking="low", overrides={"thinking": {"type": "disabled"}})
    assert sent(captured)["thinking"] == {"type": "disabled"}  # not merged into the level's budget
    assert caplog.messages[-1].endswith("thinking low: on, budget 2048, replaced by the overrides' thinking")


def test_overrides_are_not_changed(zai: ZaiCodingPlan, captured: Captured) -> None:
    overrides: dict[str, JsonValue] = {"extra_body": {"seed": 1}}
    zai.model("glm-5.4", protocol="chat-completions", api_key=KEY, overrides=overrides)
    assert overrides == {"extra_body": {"seed": 1}}
    assert sent(captured)["extra_body"] == {"tool_stream": True, "seed": 1}


# --- what it refuses ----------------------------------------------------------------------------


def test_an_unknown_model_is_refused_with_a_suggestion(zai: ZaiCodingPlan) -> None:
    with pytest.raises(ZaiCodingPlanError) as raised:
        zai.model("glm-5.5", protocol="chat-completions", api_key=KEY)
    assert str(raised.value) == (
        "zai-coding-plan has no model 'glm-5.5'; did you mean 'glm-5.4'? It has glm-5.3, glm-5.3-flash, glm-5.4"
    )


def test_an_unknown_protocol_is_refused(zai: ZaiCodingPlan) -> None:
    with pytest.raises(ZaiCodingPlanError, match="^zai-coding-plan speaks chat-completions or anthropic-messages, not 'responses'$"):
        zai.model("glm-5.4", protocol="responses", api_key=KEY)  # type: ignore[arg-type]  # the runtime guard


def test_a_protocol_z_ai_doesnt_speak_is_refused(zai: ZaiCodingPlan) -> None:
    with pytest.raises(ZaiCodingPlanError, match="^zai-coding-plan speaks chat-completions or anthropic-messages, not 'openai-responses'$"):
        zai.model("glm-5.4", protocol="openai-responses", api_key=KEY)


def test_an_unknown_thinking_level_is_refused(zai: ZaiCodingPlan) -> None:
    levels = ", ".join(THINKING_LEVELS)
    with pytest.raises(ZaiCodingPlanError, match=f"^thinking must be one of {levels}, not 'extreme'$"):
        zai.model("glm-5.4", protocol="chat-completions", api_key=KEY, thinking="extreme")  # type: ignore[arg-type]


def test_overrides_can_t_set_the_model_or_the_key(zai: ZaiCodingPlan) -> None:
    with pytest.raises(ZaiCodingPlanError, match="^overrides can't set api_key or model: they are model"):
        zai.model("glm-5.4", protocol="chat-completions", api_key=KEY, overrides={"model": "glm-5.3", "api_key": "x"})


def test_an_argument_the_streamer_doesn_t_take_is_reported(zai: ZaiCodingPlan) -> None:
    with pytest.raises(ZaiCodingPlanError, match="^glm-5.4 over chat-completions: the streamer refused the arguments: .*bogus"):
        zai.model("glm-5.4", protocol="chat-completions", api_key=KEY, overrides={"bogus": 1})

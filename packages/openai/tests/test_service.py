import json
import logging
from pathlib import Path
from typing import Any

import pytest
from pydantic import JsonValue, SecretStr

import otter_openai.service as service
from otter_models_dev.service import ModelsDev
from otter_openai.config import THINKING_LEVELS, ThinkingLevel
from otter_openai.service import OpenAIProvider, OpenAIProviderError, openai

KEY = SecretStr("stand-in-key")


class Captured:
    """Stands in for both protocols' streamers and the neutral wrapper, keeping what was asked of which."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.protocols: list[str] = []

    def streamer(self, **arguments: Any) -> str:
        self.calls.append(arguments)
        self.protocols.append("chat-completions")
        return "streamer"

    def responses(self, **arguments: Any) -> str:
        self.calls.append(arguments)
        self.protocols.append("openai-responses")
        return "responses streamer"


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch) -> Captured:
    seen = Captured()
    monkeypatch.setattr(service, "chat_completions_streamer", seen.streamer)
    monkeypatch.setattr(service, "openai_responses_streamer", seen.responses)
    monkeypatch.setattr(service, "neutral_streamer", lambda streamer: f"neutral({streamer})")
    return seen


@pytest.fixture
def provider() -> OpenAIProvider:
    return openai()


def made_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, models: dict[str, dict[str, Any]]) -> OpenAIProvider:
    """A provider reading a made-up copy of models.dev with these models."""
    limit = {"context": 1000, "output": 100}
    entries = {model_id: {"id": model_id, "name": model_id.upper(), "limit": limit} | fields for model_id, fields in models.items()}
    copy = tmp_path / "models-dev.json"
    copy.write_text(json.dumps({"openai": {"models": entries}}))
    monkeypatch.setattr(service, "models_dev", lambda: ModelsDev(copy, "https://models.dev/api.json"))
    return openai()


def sent(captured: Captured) -> dict[str, Any]:
    """The arguments of the last streamer made, the key shown as its value."""
    arguments = dict(captured.calls[-1])
    arguments["api_key"] = arguments["api_key"].get_secret_value()
    return arguments


EFFORTS = [{"type": "effort", "values": ["low", "high"]}]


# --- models ------------------------------------------------------------------------------------


def test_the_current_chat_models_come_from_models_dev_s_copy(provider: OpenAIProvider) -> None:
    listed = provider.models()
    ids = [model.id for model in listed]
    assert len(ids) == 26
    assert ids == sorted(ids)
    assert ids[0] == "gpt-5.2"
    assert not {"gpt-4o", "gpt-5.1", "text-embedding-3-small", "gpt-image-2"} & set(ids)
    luna = next(model for model in listed if model.id == "gpt-6-luna")
    assert luna.model_dump() == {
        "provider": "openai",
        "id": "gpt-6-luna",
        "name": "GPT-6 Luna",
        "protocols": ["chat-completions", "openai-responses"],
        "reasoning": True,
        "efforts": ["none", "low", "medium", "high", "xhigh", "max"],
        "tool_call": True,
        "context": 1_050_000,
        "output": 128_000,
    }


def test_models_that_can_t_chat_or_are_deprecated_aren_t_listed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = made_up(tmp_path, monkeypatch, {
        "chat": {},
        "typed-chat": {"type": "chat"},
        "embed": {"type": "embedding"},
        "old": {"status": "deprecated"},
        "beta": {"status": "beta"},
    })
    assert [model.id for model in provider.models()] == ["beta", "chat", "typed-chat"]


def test_a_copy_without_openai_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copy = tmp_path / "models-dev.json"
    copy.write_text('{"zai-coding-plan": {"models": {}}}')
    monkeypatch.setattr(service, "models_dev", lambda: ModelsDev(copy, "https://models.dev/api.json"))
    with pytest.raises(OpenAIProviderError, match="^models-dev's copy has no openai: update it"):
        openai()


def test_a_copy_in_a_shape_the_package_doesn_t_read_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copy = tmp_path / "models-dev.json"
    copy.write_text('{"openai": {"models": {"m": {"id": "m", "name": "M", "limit": {}}}}}')
    monkeypatch.setattr(service, "models_dev", lambda: ModelsDev(copy, "https://models.dev/api.json"))
    with pytest.raises(OpenAIProviderError, match="^models-dev's openai isn't what this package reads"):
        openai()


# --- what is sent -------------------------------------------------------------------------------


def test_chat_completions_gets_openai_s_settings_and_endpoint(provider: OpenAIProvider, captured: Captured) -> None:
    made: object = provider.model("gpt-6-luna", protocol="chat-completions", api_key=KEY)
    assert made == "neutral(streamer)"  # the stand-ins
    assert sent(captured) == {
        "api_key": "stand-in-key",
        "model": "gpt-6-luna",
        "base_url": "https://api.openai.com/v1",
        "max_retries": 2,
        "stream_options": {"include_usage": True},
    }
    assert captured.protocols == ["chat-completions"]


def test_openai_responses_gets_openai_s_settings_and_endpoint(provider: OpenAIProvider, captured: Captured) -> None:
    made: object = provider.model("gpt-6-luna", protocol="openai-responses", api_key=KEY, thinking="low")
    assert made == "neutral(responses streamer)"
    assert sent(captured) == {
        "api_key": "stand-in-key",
        "model": "gpt-6-luna",
        "base_url": "https://api.openai.com/v1",
        "max_retries": 2,
        "reasoning_effort": "low",
    }
    assert captured.protocols == ["openai-responses"]


def test_openai_responses_builds_a_real_streamer(provider: OpenAIProvider) -> None:
    from otter_model_stream.service import NeutralStreamer

    made = provider.model("gpt-6-luna", protocol="openai-responses", api_key=KEY, thinking="none")
    assert isinstance(made, NeutralStreamer)


@pytest.mark.parametrize(
    ("level", "effort"),
    [("none", "none"), ("minimal", "low"), ("low", "low"), ("medium", "medium"), ("high", "high"), ("xhigh", "xhigh"), ("max", "max")],
)
def test_each_level_is_sent_as_the_nearest_effort(
    provider: OpenAIProvider, captured: Captured, level: ThinkingLevel, effort: str
) -> None:
    provider.model("gpt-6-luna", protocol="chat-completions", api_key=KEY, thinking=level)
    assert sent(captured)["reasoning_effort"] == effort


def test_a_tie_goes_to_the_higher_effort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, captured: Captured) -> None:
    provider = made_up(tmp_path, monkeypatch, {"m": {"reasoning": True, "reasoning_options": EFFORTS}})
    provider.model("m", protocol="chat-completions", api_key=KEY, thinking="medium")
    assert sent(captured)["reasoning_effort"] == "high"


def test_none_is_the_lowest_effort_for_a_model_that_can_t_turn_thinking_off(
    provider: OpenAIProvider, captured: Captured, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="otter_openai"):
        provider.model("gpt-6-astra", protocol="chat-completions", api_key=KEY, thinking="none")
    assert sent(captured)["reasoning_effort"] == "low"
    assert caplog.messages == [
        "openai: gpt-6-astra over chat-completions, thinking none: reasoning_effort low "
        "(gpt-6-astra can't turn thinking off; used the lowest effort)"
    ]


def test_a_model_that_doesn_t_reason_is_sent_no_thinking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, captured: Captured, caplog: pytest.LogCaptureFixture
) -> None:
    provider = made_up(tmp_path, monkeypatch, {"plain": {}, "unlisted": {"reasoning": True}})
    with caplog.at_level(logging.INFO, logger="otter_openai"):
        provider.model("plain", protocol="chat-completions", api_key=KEY, thinking="high")
        assert "reasoning_effort" not in sent(captured)
        provider.model("unlisted", protocol="chat-completions", api_key=KEY, thinking="high")
        assert "reasoning_effort" not in sent(captured)
    assert caplog.messages == [
        "openai: plain over chat-completions, thinking high: nothing sent, plain does not reason",
        "openai: unlisted over chat-completions, thinking high: nothing sent, unlisted lists no effort levels",
    ]


def test_without_a_level_nothing_about_thinking_is_sent(
    provider: OpenAIProvider, captured: Captured, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="otter_openai"):
        provider.model("gpt-6-luna", protocol="chat-completions", api_key=KEY)
    assert "reasoning_effort" not in sent(captured)
    assert caplog.messages == ["openai: gpt-6-luna over chat-completions, no thinking settings"]
    assert "stand-in-key" not in caplog.text


# --- overrides ----------------------------------------------------------------------------------


def test_overrides_apply_last_with_objects_merged(provider: OpenAIProvider, captured: Captured) -> None:
    overrides: dict[str, JsonValue] = {
        "base_url": "http://127.0.0.1:9",
        "max_completion_tokens": 2000,
        "temperature": 0.2,
        "stream_options": {"include_usage": False},
    }
    provider.model("gpt-6-luna", protocol="chat-completions", api_key=KEY, thinking="low", overrides=overrides)
    arguments = sent(captured)
    assert arguments["base_url"] == "http://127.0.0.1:9"
    assert arguments["max_completion_tokens"] == 2000
    assert arguments["temperature"] == 0.2
    assert arguments["stream_options"] == {"include_usage": False}
    assert arguments["reasoning_effort"] == "low"
    assert arguments["max_retries"] == 2
    assert overrides["stream_options"] == {"include_usage": False}  # not changed


def test_an_override_of_reasoning_effort_replaces_the_level_s(
    provider: OpenAIProvider, captured: Captured, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="otter_openai"):
        provider.model("gpt-6-luna", protocol="chat-completions", api_key=KEY, thinking="low", overrides={"reasoning_effort": "high"})
    assert sent(captured)["reasoning_effort"] == "high"
    assert caplog.messages[-1].endswith("thinking low: reasoning_effort low, replaced by the overrides' reasoning_effort")


# --- what it refuses ----------------------------------------------------------------------------


def test_an_unknown_model_is_refused_with_suggestions(provider: OpenAIProvider) -> None:
    with pytest.raises(OpenAIProviderError, match=r"^openai has no model 'gpt-6-lune'; did you mean 'gpt-6-luna'"):
        provider.model("gpt-6-lune", protocol="chat-completions", api_key=KEY)


def test_an_unknown_model_with_nothing_close_points_to_models(provider: OpenAIProvider) -> None:
    with pytest.raises(OpenAIProviderError, match=r"^openai has no model 'claude'; models\(\) lists the ones it has$"):
        provider.model("claude", protocol="chat-completions", api_key=KEY)


def test_deprecated_models_aren_t_suggested(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = made_up(tmp_path, monkeypatch, {"gpt-old": {"status": "deprecated"}, "gpt-new": {}})
    with pytest.raises(OpenAIProviderError, match=r"did you mean 'gpt-new'\?$"):
        provider.model("gpt-nwe", protocol="chat-completions", api_key=KEY)


def test_a_model_that_can_t_chat_is_refused(provider: OpenAIProvider) -> None:
    with pytest.raises(OpenAIProviderError, match="^openai's text-embedding-3-small is an embedding model; model\\(\\) gives chat models only$"):
        provider.model("text-embedding-3-small", protocol="chat-completions", api_key=KEY)


def test_a_deprecated_model_is_refused(provider: OpenAIProvider) -> None:
    with pytest.raises(OpenAIProviderError, match="^openai's gpt-4o is deprecated; model\\(\\) builds current models only$"):
        provider.model("gpt-4o", protocol="chat-completions", api_key=KEY)


def test_anthropic_messages_is_refused(provider: OpenAIProvider) -> None:
    with pytest.raises(OpenAIProviderError, match="^openai speaks chat-completions or openai-responses, not 'anthropic-messages'$"):
        provider.model("gpt-6-luna", protocol="anthropic-messages", api_key=KEY)


def test_an_unknown_thinking_level_is_refused(provider: OpenAIProvider) -> None:
    levels = ", ".join(THINKING_LEVELS)
    with pytest.raises(OpenAIProviderError, match=f"^thinking must be one of {levels}, not 'extreme'$"):
        provider.model("gpt-6-luna", protocol="chat-completions", api_key=KEY, thinking="extreme")  # type: ignore[arg-type]


def test_overrides_can_t_set_the_model_or_the_key(provider: OpenAIProvider) -> None:
    with pytest.raises(OpenAIProviderError, match="^overrides can't set api_key or model: they are model"):
        provider.model("gpt-6-luna", protocol="chat-completions", api_key=KEY, overrides={"model": "gpt-6-sol", "api_key": "x"})


def test_an_argument_the_streamer_doesn_t_take_is_reported(provider: OpenAIProvider) -> None:
    with pytest.raises(OpenAIProviderError, match="^gpt-6-luna over chat-completions: the streamer refused the arguments: .*bogus"):
        provider.model("gpt-6-luna", protocol="chat-completions", api_key=KEY, overrides={"bogus": 1})

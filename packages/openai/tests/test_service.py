import json
import logging
from pathlib import Path
from typing import Any

import pytest
from pydantic import HttpUrl, JsonValue, SecretStr

import otter_openai.service as service
from otter_chat_completions.config import STANDARD
from otter_chat_completions.service import ChatCompletionsModel
from otter_models_dev.service import ModelsDev
from otter_openai.config import THINKING_LEVELS, ThinkingLevel
from otter_openai.service import OpenAIProvider, OpenAIProviderError, openai
from otter_openai_responses.service import OpenAIResponsesModel

KEY = SecretStr("stand-in-key")


def settings(made: object) -> dict[str, Any]:
    """The request settings the model sends on every call."""
    assert isinstance(made, ChatCompletionsModel | OpenAIResponsesModel)
    return made._settings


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


EFFORTS = [{"type": "effort", "values": ["low", "high"]}]


# --- models ------------------------------------------------------------------------------------


def test_the_current_chat_models_come_from_models_dev_s_copy(provider: OpenAIProvider) -> None:
    listed = provider.chat_models()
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
    assert [model.id for model in provider.chat_models()] == ["beta", "chat", "typed-chat"]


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


def test_chat_completions_gets_openai_s_settings_endpoint_and_origin(provider: OpenAIProvider) -> None:
    made = provider.chat_model("gpt-6-luna", protocol="chat-completions", api_key=KEY)
    assert isinstance(made, ChatCompletionsModel)
    assert made._settings == {"model": "gpt-6-luna", "stream_options": {"include_usage": True}}
    assert made._origin == "openai/chat-completions"
    assert made._dialect is STANDARD
    client = made._transport._client
    assert made._transport.base_url == "https://api.openai.com/v1"
    assert (client.api_key, client.timeout, client.max_retries) == ("stand-in-key", 600, 2)


def test_openai_responses_gets_openai_s_settings_endpoint_and_origin(provider: OpenAIProvider) -> None:
    made = provider.chat_model("gpt-6-luna", protocol="openai-responses", api_key=KEY, thinking="low")
    assert isinstance(made, OpenAIResponsesModel)
    assert made._settings == {"model": "gpt-6-luna", "reasoning": {"effort": "low"}}
    assert made._origin == "openai/openai-responses"
    client = made._transport._client
    assert made._transport.base_url == "https://api.openai.com/v1"
    assert (client.api_key, client.timeout, client.max_retries) == ("stand-in-key", 600, 2)


def test_base_url_points_both_protocols_elsewhere() -> None:
    provider = openai(base_url=HttpUrl("http://127.0.0.1:9/v1"))
    for protocol in ("chat-completions", "openai-responses"):
        made = provider.chat_model("gpt-6-luna", protocol=protocol, api_key=KEY)
        assert isinstance(made, ChatCompletionsModel | OpenAIResponsesModel)
        assert made._transport.base_url == "http://127.0.0.1:9/v1"


@pytest.mark.parametrize(
    ("level", "effort"),
    [("none", "none"), ("minimal", "low"), ("low", "low"), ("medium", "medium"), ("high", "high"), ("xhigh", "xhigh"), ("max", "max")],
)
def test_each_level_is_sent_as_the_nearest_effort_in_each_protocols_field(
    provider: OpenAIProvider, level: ThinkingLevel, effort: str
) -> None:
    assert settings(provider.chat_model("gpt-6-luna", protocol="chat-completions", api_key=KEY, thinking=level))["reasoning_effort"] == effort
    assert settings(provider.chat_model("gpt-6-luna", protocol="openai-responses", api_key=KEY, thinking=level))["reasoning"] == {
        "effort": effort
    }


def test_a_tie_goes_to_the_higher_effort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = made_up(tmp_path, monkeypatch, {"m": {"reasoning": True, "reasoning_options": EFFORTS}})
    assert settings(provider.chat_model("m", protocol="chat-completions", api_key=KEY, thinking="medium"))["reasoning_effort"] == "high"


def test_none_is_the_lowest_effort_for_a_model_that_can_t_turn_thinking_off(
    provider: OpenAIProvider, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="otter_openai"):
        made = provider.chat_model("gpt-6-astra", protocol="chat-completions", api_key=KEY, thinking="none")
        provider.chat_model("gpt-6-astra", protocol="openai-responses", api_key=KEY, thinking="none")
    assert settings(made)["reasoning_effort"] == "low"
    assert caplog.messages == [
        "openai: gpt-6-astra over chat-completions, thinking none: reasoning_effort low "
        "(gpt-6-astra can't turn thinking off; used the lowest effort)",
        "openai: gpt-6-astra over openai-responses, thinking none: reasoning.effort low "
        "(gpt-6-astra can't turn thinking off; used the lowest effort)",
    ]


def test_a_model_that_doesn_t_reason_is_sent_no_thinking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    provider = made_up(tmp_path, monkeypatch, {"plain": {}, "unlisted": {"reasoning": True}})
    with caplog.at_level(logging.INFO, logger="otter_openai"):
        assert "reasoning_effort" not in settings(provider.chat_model("plain", protocol="chat-completions", api_key=KEY, thinking="high"))
        assert "reasoning_effort" not in settings(provider.chat_model("unlisted", protocol="chat-completions", api_key=KEY, thinking="high"))
    assert caplog.messages == [
        "openai: plain over chat-completions, thinking high: nothing sent, plain does not reason",
        "openai: unlisted over chat-completions, thinking high: nothing sent, unlisted lists no effort levels",
    ]


def test_without_a_level_nothing_about_thinking_is_sent(
    provider: OpenAIProvider, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="otter_openai"):
        made = provider.chat_model("gpt-6-luna", protocol="chat-completions", api_key=KEY)
    assert "reasoning_effort" not in settings(made)
    assert caplog.messages == ["openai: gpt-6-luna over chat-completions, no thinking settings"]
    assert "stand-in-key" not in caplog.text


# --- overrides ----------------------------------------------------------------------------------


def test_overrides_are_request_fields_applied_last_with_objects_merged(provider: OpenAIProvider) -> None:
    overrides: dict[str, JsonValue] = {
        "max_completion_tokens": 2000,
        "temperature": 0.2,
        "stream_options": {"include_usage": False},
    }
    found = settings(provider.chat_model("gpt-6-luna", protocol="chat-completions", api_key=KEY, thinking="low", overrides=overrides))
    assert found == {
        "model": "gpt-6-luna",
        "stream_options": {"include_usage": False},
        "reasoning_effort": "low",
        "max_completion_tokens": 2000,
        "temperature": 0.2,
    }
    assert overrides["stream_options"] == {"include_usage": False}  # not changed


def test_responses_overrides_merge_into_its_settings(provider: OpenAIProvider) -> None:
    found = settings(provider.chat_model("gpt-6-luna", protocol="openai-responses", api_key=KEY, overrides={"prompt_cache_key": "k-1"}))
    assert found == {"model": "gpt-6-luna", "prompt_cache_key": "k-1"}


@pytest.mark.parametrize(
    ("protocol", "override", "field"),
    [
        ("chat-completions", {"reasoning_effort": "high"}, "reasoning_effort"),
        ("openai-responses", {"reasoning": {"effort": "high", "summary": "auto"}}, "reasoning"),
    ],
)
def test_an_override_of_the_effort_field_replaces_the_level_s(
    provider: OpenAIProvider, caplog: pytest.LogCaptureFixture, protocol: str, override: dict[str, JsonValue], field: str
) -> None:
    with caplog.at_level(logging.INFO, logger="otter_openai"):
        made = provider.chat_model("gpt-6-luna", protocol=protocol, api_key=KEY, thinking="low", overrides=override)
    assert settings(made)[field] == override[field]
    assert caplog.messages[-1].endswith(f", replaced by the overrides' {field}")


# --- what it refuses ----------------------------------------------------------------------------


def test_an_unknown_model_is_refused_with_suggestions(provider: OpenAIProvider) -> None:
    with pytest.raises(OpenAIProviderError, match=r"^openai has no model 'gpt-6-lune'; did you mean 'gpt-6-luna'"):
        provider.chat_model("gpt-6-lune", protocol="chat-completions", api_key=KEY)


def test_an_unknown_model_with_nothing_close_points_to_models(provider: OpenAIProvider) -> None:
    with pytest.raises(OpenAIProviderError, match=r"^openai has no model 'claude'; chat_models\(\) lists the ones it has$"):
        provider.chat_model("claude", protocol="chat-completions", api_key=KEY)


def test_deprecated_models_aren_t_suggested(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = made_up(tmp_path, monkeypatch, {"gpt-old": {"status": "deprecated"}, "gpt-new": {}})
    with pytest.raises(OpenAIProviderError, match=r"did you mean 'gpt-new'\?$"):
        provider.chat_model("gpt-nwe", protocol="chat-completions", api_key=KEY)


def test_a_model_that_can_t_chat_is_refused(provider: OpenAIProvider) -> None:
    with pytest.raises(OpenAIProviderError, match="^openai's text-embedding-3-small is an embedding model; chat_model\\(\\) gives chat models only$"):
        provider.chat_model("text-embedding-3-small", protocol="chat-completions", api_key=KEY)


def test_a_deprecated_model_is_refused(provider: OpenAIProvider) -> None:
    with pytest.raises(OpenAIProviderError, match="^openai's gpt-4o is deprecated; chat_model\\(\\) builds current models only$"):
        provider.chat_model("gpt-4o", protocol="chat-completions", api_key=KEY)


def test_anthropic_messages_is_refused(provider: OpenAIProvider) -> None:
    with pytest.raises(OpenAIProviderError, match="^openai speaks chat-completions or openai-responses, not 'anthropic-messages'$"):
        provider.chat_model("gpt-6-luna", protocol="anthropic-messages", api_key=KEY)


def test_an_unknown_thinking_level_is_refused(provider: OpenAIProvider) -> None:
    levels = ", ".join(THINKING_LEVELS)
    with pytest.raises(OpenAIProviderError, match=f"^thinking must be one of {levels}, not 'extreme'$"):
        provider.chat_model("gpt-6-luna", protocol="chat-completions", api_key=KEY, thinking="extreme")  # type: ignore[arg-type]


def test_overrides_can_t_set_the_model_the_key_or_the_endpoint(provider: OpenAIProvider) -> None:
    with pytest.raises(OpenAIProviderError, match=r"^overrides can't set api_key or model or base_url: .*openai\(base_url"):
        provider.chat_model("gpt-6-luna", protocol="chat-completions", api_key=KEY, overrides={"model": "x", "api_key": "x", "base_url": "x"})


def test_a_field_the_protocol_gives_from_the_call_is_refused(provider: OpenAIProvider) -> None:
    with pytest.raises(OpenAIProviderError, match="^gpt-6-luna over openai-responses: settings can't set store: the call gives them$"):
        provider.chat_model("gpt-6-luna", protocol="openai-responses", api_key=KEY, overrides={"store": True})

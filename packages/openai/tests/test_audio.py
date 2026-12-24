"""OpenAI's voice models: what audio_model() builds them with. Never the network."""

import logging
from typing import Any

import pytest
from pydantic import HttpUrl, JsonValue, SecretStr

from otter_openai.config import ThinkingLevel
from otter_openai.service import OpenAIProvider, OpenAIProviderError, openai
from otter_openai_live.service import OpenAILiveAudioModel
from otter_openai_realtime.service import OpenAIRealtimeAudioModel

KEY = SecretStr("stand-in-key")
TRANSCRIBED = {"input": {"transcription": {"model": "gpt-4o-mini-transcribe"}}}


@pytest.fixture
def provider() -> OpenAIProvider:
    return openai()


def settings(made: object) -> dict[str, Any]:
    """The session settings every call starts with."""
    assert isinstance(made, OpenAIRealtimeAudioModel | OpenAILiveAudioModel)
    return made._model._settings


def test_the_voice_models_are_listed_and_all_build(provider: OpenAIProvider) -> None:
    listed = provider.audio_models()
    assert [(model.id, model.protocol) for model in listed] == [
        ("gpt-live-1.1", "openai-live"),
        ("gpt-live-1.2", "openai-live"),
        ("gpt-realtime-1.5", "openai-realtime"),
        ("gpt-realtime-2.1", "openai-realtime"),
        ("gpt-realtime-2.1-mini", "openai-realtime"),
    ]
    kinds = {"openai-live": OpenAILiveAudioModel, "openai-realtime": OpenAIRealtimeAudioModel}
    for model in listed:
        assert isinstance(provider.audio_model(model.id, api_key=KEY), kinds[model.protocol])
    assert not {model.id for model in listed} & {model.id for model in provider.models()}


def test_realtime_transcribes_the_user_and_live_needs_no_settings(provider: OpenAIProvider) -> None:
    assert settings(provider.audio_model("gpt-realtime-2.1-mini", api_key=KEY)) == {
        "model": "gpt-realtime-2.1-mini",
        "audio": TRANSCRIBED,
    }
    assert settings(provider.audio_model("gpt-live-1.2", api_key=KEY)) == {"model": "gpt-live-1.2"}


@pytest.mark.parametrize("model", ["gpt-realtime-2.1-mini", "gpt-live-1.2"])
def test_base_url_points_voice_models_elsewhere(model: str) -> None:
    for provider, url in ((openai(), "https://api.openai.com/v1"), (openai(HttpUrl("http://127.0.0.1:1/v1")), "http://127.0.0.1:1/v1")):
        made = provider.audio_model(model, api_key=KEY)
        assert isinstance(made, OpenAIRealtimeAudioModel | OpenAILiveAudioModel)
        assert made._model._transport.base_url == url


@pytest.mark.parametrize(
    ("model", "level", "sent", "said"),
    [
        ("gpt-realtime-2.1-mini", "low", "low", "thinking low: reasoning.effort low"),
        ("gpt-realtime-2.1", "none", "minimal", "thinking none: reasoning.effort minimal"),
        ("gpt-realtime-2.1", "max", "xhigh", "thinking max: reasoning.effort xhigh"),
        ("gpt-realtime-1.5", "high", None, "thinking high: nothing sent, gpt-realtime-1.5 has no effort levels"),
        ("gpt-live-1.2", "high", None, "thinking high: nothing sent, gpt-live-1.2 has no effort levels"),
        ("gpt-realtime-2.1", None, None, "no thinking settings"),
    ],
)
def test_a_level_is_sent_as_the_nearest_effort_the_model_has(
    provider: OpenAIProvider, caplog: pytest.LogCaptureFixture, model: str, level: ThinkingLevel | None, sent: str | None, said: str
) -> None:
    caplog.set_level(logging.INFO, "otter_openai")
    made = settings(provider.audio_model(model, api_key=KEY, thinking=level))
    assert made.get("reasoning") == (None if sent is None else {"effort": sent})
    assert caplog.messages[-1].endswith(said)


def test_overrides_are_session_settings_applied_last_with_objects_merged(provider: OpenAIProvider) -> None:
    voice: dict[str, JsonValue] = {"audio": {"output": {"voice": "cedar"}}, "reasoning": {"effort": "high"}}
    made = settings(provider.audio_model("gpt-realtime-2.1", api_key=KEY, thinking="low", overrides=voice))
    assert made["audio"] == {**TRANSCRIBED, "output": {"voice": "cedar"}}
    assert made["reasoning"] == {"effort": "high"}


def test_transcribing_the_user_can_be_turned_off(provider: OpenAIProvider) -> None:
    off: dict[str, JsonValue] = {"audio": {"input": {"transcription": None}}}
    made = settings(provider.audio_model("gpt-realtime-2.1", api_key=KEY, overrides=off))
    assert made["audio"] == {"input": {"transcription": None}}


@pytest.mark.parametrize(
    ("model", "given", "message"),
    [
        ("gpt-realtime-2.1-min", {}, "no voice model 'gpt-realtime-2.1-min'; did you mean 'gpt-realtime-2.1-mini'"),
        ("zzz", {}, r"no voice model 'zzz'; audio_models\(\) lists the ones it has"),
        ("gpt-live-1.2", {"thinking": "lots"}, "thinking must be one of"),
        ("gpt-live-1.2", {"overrides": {"model": "x", "api_key": "y"}}, "can't set api_key or model"),
        ("gpt-live-1.2", {"overrides": {"instructions": "x"}}, "gpt-live-1.2 over openai-live: settings can't set instructions"),
        ("gpt-realtime-2.1", {"overrides": {"tools": []}}, "gpt-realtime-2.1 over openai-realtime: settings can't set tools"),
    ],
)
def test_what_it_can_t_use_is_refused(provider: OpenAIProvider, model: str, given: dict[str, Any], message: str) -> None:
    with pytest.raises(OpenAIProviderError, match=message):
        provider.audio_model(model, api_key=KEY, **given)

from typing import Any

import pytest
from pydantic import SecretStr

from otter_anthropic_messages.service import AnthropicMessagesStreamer
from otter_chat_completions.service import ChatCompletionsStreamer
from otter_core.config import load_config
from otter_model_catalog.config import ProviderConfig
from otter_model_catalog.service import PROVIDERS_DIR, Catalog, CatalogError, Provider, model, provider_data
from otter_model_stream.service import NeutralStreamer

ZAI = "zai-coding-plan"
SHIPPED_ZAI = load_config(PROVIDERS_DIR / f"{ZAI}.yaml", ProviderConfig)
KEY = SecretStr("sk-test")


def make(models_dev: dict[str, Any], *, keys: bool = True, **configs: dict[str, Any]) -> Catalog:
    """A catalog of the shipped zai-coding-plan settings plus `configs`, over the fixture's models.dev data."""
    settings: dict[str, ProviderConfig] = {ZAI: SHIPPED_ZAI}
    settings |= {provider_id: ProviderConfig.model_validate(config) for provider_id, config in configs.items()}
    providers = {pid: Provider(pid, config, provider_data(models_dev, pid)) for pid, config in settings.items()}
    return Catalog(providers, api_keys={pid: KEY for pid in providers} if keys else {})


ANTHROPIC = {"anthropic-messages": {"settings": {"max_tokens": 1000}}}


@pytest.mark.parametrize(
    ("provider", "model_id", "message"),
    [
        ("zai-coding", "glm-5.4", "no provider 'zai-coding' in the catalog \\(known: zai-coding-plan\\); did you mean zai-coding-plan"),
        (ZAI, "glm-5.5", "no model 'glm-5.5' for zai-coding-plan; did you mean glm-5.4"),
    ],
)
def test_unknown_names(models_dev: dict[str, Any], provider: str, model_id: str, message: str) -> None:
    with pytest.raises(CatalogError, match=message):
        make(models_dev).resolve(provider, model_id)


def test_keys_must_be_for_known_providers(models_dev: dict[str, Any]) -> None:
    providers = {ZAI: Provider(ZAI, SHIPPED_ZAI, provider_data(models_dev, ZAI))}
    with pytest.raises(CatalogError, match="api_keys names providers the catalog doesn't know: zai \\(known: zai-coding-plan\\)"):
        Catalog(providers, api_keys={"zai": KEY})


# --- choosing the protocol -----------------------------------------------------------------


def test_protocol_defaults_to_models_dev(models_dev: dict[str, Any]) -> None:
    resolution = make(models_dev).resolve(ZAI, "glm-5.4")
    assert (resolution.protocol, resolution.protocol_reason) == ("chat-completions", "models.dev")
    assert resolution.streamer == "otter_chat_completions:chat_completions_streamer"


def test_protocol_can_be_asked_for(models_dev: dict[str, Any]) -> None:
    resolution = make(models_dev).resolve(ZAI, "glm-5.4", protocol="anthropic-messages")
    assert (resolution.protocol, resolution.protocol_reason) == ("anthropic-messages", "asked for")
    assert resolution.streamer == "otter_anthropic_messages:anthropic_messages_streamer"
    assert resolution.arguments["base_url"] == "https://api.z.ai/api/anthropic"
    assert resolution.arguments["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_unconfigured_protocol_is_refused(models_dev: dict[str, Any]) -> None:
    catalog = make(models_dev, zai={"protocols": {"chat-completions": {}}})
    with pytest.raises(CatalogError, match="zai has no settings for anthropic-messages \\(configured: chat-completions\\)"):
        catalog.resolve("zai", "glm-4.7", protocol="anthropic-messages")


def test_the_only_configured_protocol_is_used(models_dev: dict[str, Any]) -> None:
    """models.dev gives zenmux's minimax model the Anthropic protocol; only chat completions is set up."""
    resolution = make(models_dev, zenmux={"protocols": {"chat-completions": {}}}).resolve("zenmux", "minimax/minimax-m2.5")
    assert resolution.protocol == "chat-completions"
    assert resolution.protocol_reason == "the only protocol configured for zenmux"
    assert resolution.arguments["base_url"] == "https://zenmux.ai/api/v1"  # the provider's, not the model's


def test_a_models_own_protocol_and_url_are_used(models_dev: dict[str, Any]) -> None:
    catalog = make(models_dev, zenmux={"protocols": {"chat-completions": {}, **ANTHROPIC}})
    resolution = catalog.resolve("zenmux", "minimax/minimax-m2.5")
    assert (resolution.protocol, resolution.protocol_reason) == ("anthropic-messages", "models.dev")
    assert resolution.arguments["base_url"] == "https://zenmux.ai/api/anthropic"  # the SDK adds /v1 itself
    assert catalog.resolve("zenmux", "x-ai/grok-4.3").protocol == "chat-completions"


def test_anthropic_uses_its_own_api_when_models_dev_gives_none(models_dev: dict[str, Any]) -> None:
    resolution = make(models_dev, anthropic={"protocols": ANTHROPIC}).resolve("anthropic", "claude-opus-5-5")
    assert resolution.arguments["base_url"] == "https://api.anthropic.com"


def test_ambiguous_protocol_must_be_chosen(models_dev: dict[str, Any]) -> None:
    models_dev["zai"]["npm"] = "some-other-ai-sdk-provider"
    catalog = make(models_dev, zai={"protocols": {
        "chat-completions": {"base_url": "https://llm.test/v1"},
        "anthropic-messages": {"base_url": "https://llm.test", "settings": {"max_tokens": 1000}},
    }})
    with pytest.raises(CatalogError, match="models.dev gives no protocol we support; choose a protocol"):
        catalog.resolve("zai", "glm-4.7")
    assert catalog.resolve("zai", "glm-4.7", protocol="anthropic-messages").protocol == "anthropic-messages"


def test_a_protocol_without_a_url_needs_a_base_url(models_dev: dict[str, Any]) -> None:
    catalog = make(models_dev, zai={"protocols": {"anthropic-messages": {}}})
    with pytest.raises(CatalogError, match="models.dev gives no anthropic-messages URL for zai; set protocols"):
        catalog.resolve("zai", "glm-4.7")


def test_url_placeholders_need_a_base_url(models_dev: dict[str, Any]) -> None:
    models_dev["zai"]["api"] = "https://${RESOURCE}.example/v1"
    catalog = make(models_dev, zai={"protocols": {"chat-completions": {}}})
    with pytest.raises(CatalogError, match="has placeholders"):
        catalog.resolve("zai", "glm-4.7")


# --- the streamer's arguments --------------------------------------------------------------


def test_arguments_are_layered(models_dev: dict[str, Any]) -> None:
    resolution = make(models_dev).resolve(
        ZAI, "glm-5.4", thinking="medium", overrides={"timeout": 30, "temperature": 0.2, "extra_body": {"x": 1}}
    )
    assert resolution.arguments == {
        "base_url": "https://api.z.ai/api/coding/paas/v4",
        "api_key": "**********",
        "model": "glm-5.4",
        "timeout": 30,
        "max_retries": 2,
        "max_tokens": 4096,
        "stream_options": {"include_usage": True},
        "extra_body": {"tool_stream": True, "x": 1},
        "reasoning_effort": "high",
        "temperature": 0.2,
    }
    assert resolution.thinking is not None and resolution.thinking.applied == "effort: high"


def test_protocol_thinking_options_add_to_the_models_own(models_dev: dict[str, Any]) -> None:
    """Z.ai's Anthropic endpoint can turn thinking off, which models.dev doesn't list for glm-5.4."""
    catalog = make(models_dev)
    off = catalog.resolve(ZAI, "glm-5.4", protocol="anthropic-messages", thinking="none")
    assert off.arguments["thinking"] == {"type": "disabled"}
    on = catalog.resolve(ZAI, "glm-5.4", protocol="anthropic-messages", thinking="high")
    assert on.arguments["thinking"] == {"type": "enabled", "budget_tokens": 4095}  # kept below max_tokens 4096
    chat = catalog.resolve(ZAI, "glm-5.4", thinking="none")
    assert chat.arguments["reasoning_effort"] == "low"  # chat completions can't turn it off


def test_an_overridden_max_tokens_bounds_the_budget(models_dev: dict[str, Any]) -> None:
    resolution = make(models_dev).resolve(
        ZAI, "glm-5.4", protocol="anthropic-messages", thinking="high", overrides={"max_tokens": 32000}
    )
    assert resolution.arguments["thinking"] == {"type": "enabled", "budget_tokens": 16384}
    assert resolution.arguments["max_tokens"] == 32000


@pytest.mark.parametrize("key", ["base_url", "api_key", "model"])
def test_overrides_cant_set_what_the_catalog_sets(models_dev: dict[str, Any], key: str) -> None:
    with pytest.raises(CatalogError, match=f"overrides: {key} can't be set here"):
        make(models_dev).resolve(ZAI, "glm-5.4", overrides={key: "x"})


def test_provider_settings_cant_set_what_the_catalog_sets() -> None:
    with pytest.raises(ValueError, match="model can't be set here"):
        ProviderConfig.model_validate({"protocols": {"chat-completions": {"settings": {"model": "x"}}}})


def test_without_a_key_resolving_works_and_building_fails(models_dev: dict[str, Any]) -> None:
    catalog = make(models_dev, keys=False)
    assert catalog.resolve(ZAI, "glm-5.4").arguments["api_key"] is None
    with pytest.raises(CatalogError, match="no API key for zai-coding-plan: give it in the catalog's api_keys"):
        catalog.model(ZAI, "glm-5.4")


# --- building --------------------------------------------------------------------------------


def test_a_model_is_the_protocols_streamer_made_neutral(models_dev: dict[str, Any]) -> None:
    catalog = make(models_dev)
    chat = model(catalog, ZAI, "glm-5.4", thinking="low")
    assert isinstance(chat, NeutralStreamer)
    streamer = chat._streamer  # noqa: SLF001  # what the catalog built
    assert isinstance(streamer, ChatCompletionsStreamer)
    assert streamer._settings.reasoning_effort == "low"  # noqa: SLF001
    assert streamer._settings.extra_body == {"tool_stream": True}  # noqa: SLF001

    anthropic = catalog.model(ZAI, "glm-5.4", protocol="anthropic-messages", thinking="none")
    assert isinstance(anthropic._streamer, AnthropicMessagesStreamer)  # noqa: SLF001


def test_arguments_the_streamer_refuses_fail_when_building(models_dev: dict[str, Any]) -> None:
    catalog = make(models_dev)
    with pytest.raises(CatalogError, match="(?s)chat_completions_streamer's arguments are invalid.*temperature"):
        catalog.model(ZAI, "glm-5.4", overrides={"temperature": 9})
    with pytest.raises(CatalogError, match="Unexpected keyword argument"):
        catalog.model(ZAI, "glm-5.4", overrides={"no_such_setting": 1})


# --- the provider file's corrections -------------------------------------------------------


def test_the_provider_file_corrects_and_adds_models(models_dev: dict[str, Any]) -> None:
    catalog = make(models_dev, zai={
        "protocols": {"chat-completions": {}},
        "models": {"glm-4.7": {"tool_call": False}, "glm-9": {"name": "GLM-9", "tool_call": True}},
    })
    assert catalog.model_source("zai", "glm-4.7") == "models.dev, corrected by the provider file"
    assert catalog.model_source("zai", "glm-9") == "the provider file"
    assert catalog.model_source("zai", "glm-5.2") == "models.dev"
    corrected = catalog.model_info("zai", "glm-4.7")
    assert not corrected.tool_call and corrected.reasoning  # the rest of models.dev's data is kept
    assert catalog.resolve("zai", "glm-9").arguments["model"] == "glm-9"


# --- listing -------------------------------------------------------------------------------


def test_models_lists_a_providers_models(models_dev: dict[str, Any]) -> None:
    catalog = make(models_dev)
    listed = catalog.models(ZAI)
    assert [summary.id for summary in listed] == ["glm-5.3", "glm-5.3-flash", "glm-5.4"]
    assert len(catalog.models(ZAI, include_deprecated=True)) == 8
    glm = listed[-1]
    assert (glm.protocol, glm.protocols) == ("chat-completions", ["chat-completions", "anthropic-messages"])
    assert glm.thinking_options == [{"type": "effort", "values": ["low", "high", "max"]}]
    assert glm.tool_call and glm.reasoning and not glm.deprecated
    assert glm.source == "models.dev"

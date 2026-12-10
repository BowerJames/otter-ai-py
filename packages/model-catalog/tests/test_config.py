from pathlib import Path

import pytest

from otter_core.config import ConfigError, load_config
from otter_model_catalog.config import CatalogFile, CatalogModelConfig, CatalogStreamConfig, ProviderConfig, StreamOverrides
from otter_model_catalog.service import BUILTIN_PROVIDERS_DIR, NPM_PROTOCOLS, builtin_providers

REFERENCE_CONFIGS = Path(__file__).parents[1] / "configs"

VALID = """
model: glm
messages:
  - role: user
    content: hi
"""

COMPONENT = """
provider: zai-coding-plan
model: glm-5.4
"""

PROVIDER = """
api_key: ${KEY}
protocols:
  chat-completions: {}
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("path", sorted(BUILTIN_PROVIDERS_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_builtin_providers_are_valid(path: Path, models_dev: dict[str, dict[str, object]]) -> None:
    load_config(path, ProviderConfig)
    assert path.stem in models_dev, "a built-in provider file is named after its models.dev provider id"


def test_builtin_providers_cover_their_models_thinking_options(models_dev: dict[str, dict[str, object]]) -> None:
    """Every kind of thinking option a provider's models offer can be sent over the protocol
    models.dev gives them, and every protocol section can send what it adds."""
    for provider_id, config in builtin_providers().items():
        models = models_dev[provider_id]["models"]
        native = NPM_PROTOCOLS[str(models_dev[provider_id]["npm"])]
        assert isinstance(models, dict)
        offered = {option["type"] for model in models.values() for option in model.get("reasoning_options") or []}
        for protocol, settings in config.protocols.items():
            kinds = {option.type for option in settings.thinking_options or []}
            if protocol == native:
                kinds |= offered
            thinking = settings.thinking
            sendable = {kind for kind in ("effort", "toggle", "budget_tokens") if getattr(thinking, kind, None)}
            assert kinds <= sendable, f"{provider_id} {protocol}: can't send {kinds - sendable} thinking"


@pytest.mark.parametrize("path", sorted((REFERENCE_CONFIGS / "commands" / "stream").iterdir()), ids=lambda p: p.name)
def test_reference_stream_configs_are_valid_and_name_reference_components(path: Path) -> None:
    config = load_config(path, CatalogStreamConfig)
    assert isinstance(config.model, str)
    load_config(REFERENCE_CONFIGS / "components" / "model" / f"{config.model}.yaml", CatalogModelConfig)


@pytest.mark.parametrize("path", sorted((REFERENCE_CONFIGS / "components" / "model").iterdir()), ids=lambda p: p.name)
def test_reference_model_components_are_valid(path: Path) -> None:
    load_config(path, CatalogModelConfig)


@pytest.mark.parametrize("path", sorted((REFERENCE_CONFIGS / "components" / "catalog").iterdir()), ids=lambda p: p.name)
def test_reference_catalog_files_are_valid(path: Path) -> None:
    load_config(path, CatalogFile)


def test_minimal_configs(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, VALID), CatalogStreamConfig)
    assert (config.model, config.system_message, config.tools) == ("glm", None, [])
    component = load_config(write(tmp_path, COMPONENT), CatalogModelConfig)
    assert (component.catalog, component.protocol, component.thinking) == (None, None, None)
    assert component.overrides == StreamOverrides()


def test_the_model_can_be_written_inline(tmp_path: Path) -> None:
    text = "model: {provider: p, model: m, catalog: {budget_tokens: {low: 2048}}}\nsystem_message: Be brief.\n"
    config = load_config(write(tmp_path, text), CatalogStreamConfig)
    assert isinstance(config.model, CatalogModelConfig) and config.model.provider == "p"
    assert isinstance(config.model.catalog, CatalogFile)
    assert config.messages == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("model: m\n", "give a system_message, messages, or both"),
        (VALID.replace("role: user", "role: system"), "does not match any of the expected tags"),
        (VALID + "  - {role: tool, tool_call_id: x, content: r}\n", "does not answer a tool call"),
        (VALID + "provider: p\n", "Extra inputs are not permitted"),
    ],
)
def test_invalid_stream_configs_are_rejected(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, text), CatalogStreamConfig)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (COMPONENT + "thinking: extreme\n", "thinking"),
        (COMPONENT + "protocol: responses\n", "protocol"),
        (COMPONENT + "overrides: {request: {messages: []}}\n", "messages cannot be set here"),
        (COMPONENT + "overrides: {request: {system: x, model: x}}\n", "model, system cannot be set here"),
        (COMPONENT + "overrides: {other: {}}\n", "Extra inputs are not permitted"),
        (COMPONENT + "messages: []\n", "Extra inputs are not permitted"),
    ],
)
def test_invalid_model_components_are_rejected(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, text), CatalogModelConfig)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("api_key: sk-literal\nprotocols: {chat-completions: {}}\n", "api_key"),
        ("api_key: ${KEY}\nprotocols: {}\n", "protocols"),
        ("protocols: {chat-completions: {}}\n", "no api_key for chat-completions"),
        ("api_key: ${KEY}\nprotocols: {responses: {}}\n", "protocols"),
        (PROVIDER.replace("{}", "{request: {model: x}}"), "model cannot be set here"),
        (PROVIDER.replace("{}", "{caching: {system: 1h}}"), "caching applies to anthropic-messages only"),
        (PROVIDER.replace("{}", "{thinking: {toggle: {enable: {}}}}"), "disable"),
        (PROVIDER.replace("{}", "{thinking_options: [{type: adaptive}]}"), "thinking_options"),
    ],
)
def test_invalid_provider_configs_are_rejected(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, text), ProviderConfig)


def test_a_protocol_can_bring_its_own_key(tmp_path: Path) -> None:
    text = "protocols:\n  chat-completions: {api_key: '${A}'}\n  anthropic-messages: {api_key: '${B}'}\n"
    config = load_config(write(tmp_path, text), ProviderConfig)
    assert config.api_key is None and config.protocols["anthropic-messages"].api_key == "${B}"


def test_provider_api_key_stays_a_reference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UNSET_KEY", raising=False)
    config = load_config(write(tmp_path, PROVIDER.replace("${KEY}", "${UNSET_KEY}")), ProviderConfig)
    assert config.api_key == "${UNSET_KEY}"  # resolved only when a stream for it is built

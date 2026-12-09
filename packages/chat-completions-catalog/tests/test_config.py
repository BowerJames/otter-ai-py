from pathlib import Path

import pytest

from otter_chat_completions_catalog.config import CatalogStreamConfig, ProviderConfig, ProvidersConfig
from otter_chat_completions_catalog.service import BUILTIN_PROVIDERS_DIR, builtin_providers
from otter_core.config import ConfigError, load_config

REFERENCE_CONFIGS = Path(__file__).parents[1] / "configs"

VALID = """
provider: zai-coding-plan
model: glm-5.4
messages:
  - role: user
    content: hi
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("path", sorted(BUILTIN_PROVIDERS_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_builtin_providers_are_valid(path: Path, models_dev: dict[str, dict[str, object]]) -> None:
    config = load_config(path, ProviderConfig)
    assert path.stem in models_dev, "a built-in provider file is named after its models.dev provider id"
    assert config.api_key.startswith("${")


def test_builtin_providers_cover_their_models_thinking_options(models_dev: dict[str, dict[str, object]]) -> None:
    for provider_id, config in builtin_providers().items():
        models = models_dev[provider_id]["models"]
        assert isinstance(models, dict)
        kinds = {option["type"] for model in models.values() for option in model.get("reasoning_options") or []}
        sendable = {kind for kind in ("effort", "toggle", "budget_tokens") if getattr(config.thinking, kind) is not None}
        assert kinds <= sendable, f"{provider_id}: models offer {kinds - sendable} thinking, which it can't send"


@pytest.mark.parametrize("path", sorted((REFERENCE_CONFIGS / "stream").iterdir()), ids=lambda p: p.name)
def test_reference_stream_configs_are_valid(path: Path) -> None:
    load_config(path, CatalogStreamConfig)


@pytest.mark.parametrize("path", sorted((REFERENCE_CONFIGS / "providers").iterdir()), ids=lambda p: p.name)
def test_reference_providers_files_are_valid(path: Path) -> None:
    load_config(path, ProvidersConfig)


def test_minimal_stream_config(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, VALID), CatalogStreamConfig)
    assert (config.providers, config.thinking, config.system_message, config.tools) == (None, None, None, [])
    assert config.overrides.client == {} and config.overrides.request == {}


def test_system_message_alone_is_enough(tmp_path: Path) -> None:
    text = "provider: p\nmodel: m\nsystem_message: Be brief.\n"
    assert load_config(write(tmp_path, text), CatalogStreamConfig).messages == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("provider: p\nmodel: m\n", "give a system_message, messages, or both"),
        (VALID.replace("role: user", "role: system"), "does not match any of the expected tags"),
        (VALID + "thinking: extreme\n", "thinking"),
        (VALID + "overrides: {request: {messages: []}}\n", "messages cannot be set here"),
        (VALID + "overrides: {request: {tools: [], model: x}}\n", "model, tools cannot be set here"),
        (VALID + "overrides: {other: {}}\n", "Extra inputs are not permitted"),
    ],
)
def test_invalid_stream_configs_are_rejected(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, text), CatalogStreamConfig)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("api_key: sk-literal\n", "api_key"),
        ("api_key: ${KEY}\nrequest: {model: x}\n", "model cannot be set here"),
        ("api_key: ${KEY}\nsystem_role: user\n", "system_role"),
        ("api_key: ${KEY}\nthinking: {effort: max_effort}\n", "effort"),
        ("api_key: ${KEY}\nthinking: {toggle: {enable: {}}}\n", "disable"),
    ],
)
def test_invalid_provider_configs_are_rejected(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, text), ProviderConfig)


def test_provider_api_key_stays_a_reference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UNSET_KEY", raising=False)
    config = load_config(write(tmp_path, "api_key: ${UNSET_KEY}\n"), ProviderConfig)
    assert config.api_key == "${UNSET_KEY}"  # resolved only when a stream for it is built

"""The data that ships with the package, and the generator's view of models.dev."""

from pathlib import Path
from typing import Any

import pytest

from otter_model_catalog.config import ProviderData
from otter_model_catalog.service import (
    MODELS_DIR,
    NPM_PROTOCOLS,
    PROVIDERS_DIR,
    CatalogError,
    provider_data,
    shipped_providers,
)


def test_every_shipped_provider_loads_with_its_generated_data() -> None:
    providers = shipped_providers()
    assert providers, "the package ships at least one provider"
    assert sorted(providers) == sorted(path.stem for path in PROVIDERS_DIR.glob("*.yaml"))
    assert sorted(providers) == sorted(path.stem for path in MODELS_DIR.glob("*.json"))
    for provider in providers.values():
        assert provider.data.models, f"{provider.id}: the generated data lists no models"


def test_shipped_providers_can_send_their_models_thinking_options() -> None:
    """Every kind of thinking option a provider's models offer can be sent over the protocol
    models.dev gives them, and every protocol section can send what it adds."""
    for provider in shipped_providers().values():
        native = NPM_PROTOCOLS[provider.data.provider.npm]
        offered = {option.type for model in provider.data.models.values() for option in model.reasoning_options}
        for protocol, settings in provider.config.protocols.items():
            kinds = {option.type for option in settings.thinking_options}
            if protocol == native:
                kinds |= offered
            sendable = {kind for kind in ("effort", "toggle", "budget_tokens") if getattr(settings.thinking, kind, None)}
            assert kinds <= sendable, f"{provider.id} {protocol}: can't send {kinds - sendable} thinking"


def write(directory: Path, name: str, text: str) -> None:
    directory.mkdir(exist_ok=True)
    (directory / name).write_text(text, encoding="utf-8")


def test_provider_settings_need_generated_data(tmp_path: Path) -> None:
    write(tmp_path / "providers", "p.yaml", "protocols: {chat-completions: {}}\n")
    (tmp_path / "models").mkdir()
    with pytest.raises(CatalogError, match="no generated data for p: run scripts/generate_catalog.py"):
        shipped_providers(tmp_path / "providers", tmp_path / "models")


def test_generated_data_needs_provider_settings(tmp_path: Path) -> None:
    (tmp_path / "providers").mkdir()
    write(tmp_path / "models", "p.json", '{"source": "s", "provider": {"id": "p"}, "models": {}}')
    with pytest.raises(CatalogError, match="generated data without provider settings: p"):
        shipped_providers(tmp_path / "providers", tmp_path / "models")


def test_generated_data_must_be_for_its_provider(tmp_path: Path) -> None:
    write(tmp_path / "providers", "p.yaml", "protocols: {chat-completions: {}}\n")
    write(tmp_path / "models", "p.json", '{"source": "s", "provider": {"id": "q"}, "models": {}}')
    with pytest.raises(CatalogError, match="holds provider 'q', not 'p'"):
        shipped_providers(tmp_path / "providers", tmp_path / "models")


def test_provider_data_keeps_what_the_catalog_reads(models_dev: dict[str, Any]) -> None:
    models_dev["zenmux"]["models"]["x-ai/grok-4.3"]["cost"] = {"input": 1}  # a field the catalog doesn't read
    data = provider_data(models_dev, "zenmux", source="fixture")
    assert data.source == "fixture"
    assert data.provider.id == "zenmux" and data.provider.api == "https://zenmux.ai/api/v1"
    grok = data.models["x-ai/grok-4.3"]
    assert grok.reasoning_options[0].values == ["none", "low", "medium", "high"]
    assert "cost" not in grok.model_dump()
    minimax = data.models["minimax/minimax-m2.5"]
    assert minimax.provider is not None and minimax.provider.npm == "@ai-sdk/anthropic"
    # what the generator writes reads back the same
    assert ProviderData.model_validate_json(data.model_dump_json(exclude_defaults=True)) == data


def test_provider_data_needs_a_models_dev_provider(models_dev: dict[str, Any]) -> None:
    with pytest.raises(CatalogError, match="models.dev has no provider 'zai-coding'; did you mean zai-coding-plan"):
        provider_data(models_dev, "zai-coding")

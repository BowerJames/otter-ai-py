from pathlib import Path

import pytest
from pydantic import Field, SecretStr

from otter_core.config import ENV_REFERENCE_PATTERN, BaseConfig, ConfigError, EnvSecret, load_config


class ApiConfig(BaseConfig):
    model: str
    api_key: EnvSecret = Field(description="API key, as an environment variable reference.")


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "api.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_reference_resolves_from_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_API_KEY", "sk-real-value")
    config = load_config(write(tmp_path, "model: m\napi_key: ${TEST_API_KEY}\n"), ApiConfig)
    assert config.api_key.get_secret_value() == "sk-real-value"


def test_resolved_secret_is_masked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_API_KEY", "sk-real-value")
    config = load_config(write(tmp_path, "model: m\napi_key: ${TEST_API_KEY}\n"), ApiConfig)
    assert "sk-real-value" not in repr(config)
    assert "sk-real-value" not in str(config)
    assert "sk-real-value" not in config.model_dump_json()


def test_literal_secret_is_rejected_without_echoing_it(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"must reference an environment variable") as exc_info:
        load_config(write(tmp_path, "model: m\napi_key: sk-pasted-by-mistake\n"), ApiConfig)
    assert "sk-pasted-by-mistake" not in str(exc_info.value)


@pytest.mark.parametrize("value", ["${lowercase}", "$TEST_API_KEY", "prefix-${TEST_API_KEY}", "${}"])
def test_malformed_references_are_rejected(tmp_path: Path, value: str) -> None:
    with pytest.raises(ConfigError, match="must reference an environment variable"):
        load_config(write(tmp_path, f'model: m\napi_key: "{value}"\n'), ApiConfig)


def test_unset_variable_names_the_variable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_UNSET_KEY", raising=False)
    with pytest.raises(ConfigError, match="environment variable TEST_UNSET_KEY is not set"):
        load_config(write(tmp_path, "model: m\napi_key: ${TEST_UNSET_KEY}\n"), ApiConfig)


def test_empty_variable_counts_as_unset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_API_KEY", "")
    with pytest.raises(ConfigError, match="TEST_API_KEY is not set"):
        load_config(write(tmp_path, "model: m\napi_key: ${TEST_API_KEY}\n"), ApiConfig)


def test_code_can_construct_with_a_secretstr() -> None:
    config = ApiConfig(model="m", api_key=SecretStr("sk-test"))
    assert config.api_key.get_secret_value() == "sk-test"


def test_schema_requires_a_reference() -> None:
    schema = ApiConfig.model_json_schema()["properties"]["api_key"]
    assert schema["pattern"] == ENV_REFERENCE_PATTERN
    assert schema["type"] == "string"
    assert schema["description"] == "API key, as an environment variable reference."


def test_other_validation_errors_do_not_echo_values(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as exc_info:
        load_config(write(tmp_path, "model: m\napi_kye: sk-typo-field\n"), ApiConfig)
    assert "sk-typo-field" not in str(exc_info.value)
    assert "api_kye" in str(exc_info.value)

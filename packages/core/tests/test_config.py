from pathlib import Path

import pytest
from pydantic import Field

from otter_core.config import SUPPORTED_SUFFIXES, BaseConfig, ConfigError, load_config


class SampleConfig(BaseConfig):
    name: str
    retries: int = Field(default=3, ge=0)


SAME_CONFIG_IN_EVERY_FORMAT = {
    ".yaml": "name: otter\nretries: 5\n",
    ".yml": "name: otter\nretries: 5\n",
    ".toml": 'name = "otter"\nretries = 5\n',
    ".json": '{"name": "otter", "retries": 5}',
}


def write(tmp_path: Path, filename: str, text: str) -> Path:
    path = tmp_path / filename
    path.write_text(text, encoding="utf-8")
    return path


def test_every_supported_format_is_covered() -> None:
    assert set(SAME_CONFIG_IN_EVERY_FORMAT) == set(SUPPORTED_SUFFIXES)


@pytest.mark.parametrize(("suffix", "text"), SAME_CONFIG_IN_EVERY_FORMAT.items())
def test_loads_each_format(tmp_path: Path, suffix: str, text: str) -> None:
    config = load_config(write(tmp_path, f"config{suffix}", text), SampleConfig)
    assert config == SampleConfig(name="otter", retries=5)


def test_suffix_is_case_insensitive(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, "config.YAML", "name: otter\n"), SampleConfig)
    assert config.name == "otter"


@pytest.mark.parametrize(
    ("filename", "text", "message"),
    [
        ("config.ini", "name=otter", "unsupported config format '.ini'"),
        ("config.yaml", "name: [unclosed", "invalid syntax"),
        ("config.yaml", "- just\n- a list\n", "top level must be a mapping, got list"),
        ("config.yaml", "", "top level must be a mapping, got NoneType"),
        ("config.yaml", "name: otter\nnmae: typo\n", "Extra inputs are not permitted"),
        ("config.yaml", "retries: 1\n", "name\n  Field required"),
        ("config.json", '{"name": "otter", "retries": -1}', "greater than or equal to 0"),
    ],
)
def test_errors_name_the_file(tmp_path: Path, filename: str, text: str, message: str) -> None:
    path = write(tmp_path, filename, text)
    with pytest.raises(ConfigError) as exc_info:
        load_config(path, SampleConfig)
    assert str(exc_info.value).startswith(f"{path}: ")
    assert message in str(exc_info.value)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read config"):
        load_config(tmp_path / "missing.yaml", SampleConfig)


def test_configs_are_immutable() -> None:
    config = SampleConfig(name="otter")
    with pytest.raises(ValueError, match="frozen"):
        config.name = "changed"  # type: ignore[misc]


def test_validation_errors_do_not_echo_values(tmp_path: Path) -> None:
    """A secret typed into the wrong field must not leak into the error message."""
    with pytest.raises(ConfigError) as exc_info:
        load_config(write(tmp_path, "sample.yaml", "name: n\nnmae: sk-typo-field\n"), SampleConfig)
    assert "sk-typo-field" not in str(exc_info.value)
    assert "nmae" in str(exc_info.value)

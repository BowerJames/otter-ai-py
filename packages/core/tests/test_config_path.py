from pathlib import Path

import pytest

from otter_core.config import ConfigError, config_path
from otter_core.paths import ROOT_ENV_VAR


def make_config(root: Path, filename: str, package: str = "pkg", command: str = "run") -> Path:
    directory = root / package / command
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.write_text("x: 1\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("filename", ["dev.yaml", "dev.yml", "dev.toml", "dev.json"])
def test_name_resolves_under_package_and_command(tmp_path: Path, filename: str) -> None:
    expected = make_config(tmp_path, filename)
    assert config_path("dev", package="pkg", command="run", root=tmp_path) == expected


def test_name_uses_the_local_root_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path))
    expected = make_config(tmp_path, "dev.yaml")
    assert config_path("dev", package="pkg", command="run") == expected.resolve()


@pytest.mark.parametrize("ref", ["./dev.yaml", "configs/dev", "dev.yaml", "/abs/dev.json", "dev.TOML"])
def test_paths_are_returned_as_given(tmp_path: Path, ref: str) -> None:
    assert config_path(ref, package="pkg", command="run", root=tmp_path) == Path(ref)


def test_ambiguous_name_is_an_error(tmp_path: Path) -> None:
    make_config(tmp_path, "dev.yaml")
    make_config(tmp_path, "dev.json")
    with pytest.raises(ConfigError, match=r"ambiguous .*dev\.yaml, dev\.json"):
        config_path("dev", package="pkg", command="run", root=tmp_path)


def test_missing_name_lists_what_is_available(tmp_path: Path) -> None:
    make_config(tmp_path, "alpha.yaml")
    make_config(tmp_path, "beta.toml")
    make_config(tmp_path, "notes.txt")
    with pytest.raises(ConfigError, match=r"no config named 'dev' .*\(available: alpha, beta\)"):
        config_path("dev", package="pkg", command="run", root=tmp_path)


def test_missing_directory_says_so(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"no configs there yet"):
        config_path("dev", package="pkg", command="run", root=tmp_path)


def test_other_commands_configs_are_not_found(tmp_path: Path) -> None:
    make_config(tmp_path, "dev.yaml", command="other")
    with pytest.raises(ConfigError, match="no config named 'dev'"):
        config_path("dev", package="pkg", command="run", root=tmp_path)

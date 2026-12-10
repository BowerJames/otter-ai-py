from pathlib import Path

import pytest

from otter_core.config import BaseConfig, ConfigError, command_config_path, component_config_path, resolve_component
from otter_core.paths import ROOT_ENV_VAR, data_dir


def make_config(root: Path, filename: str, *parts: str) -> Path:
    directory = root.joinpath(*(parts or ("commands", "pkg", "run")))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.write_text("x: 1\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("filename", ["dev.yaml", "dev.yml", "dev.toml", "dev.json"])
def test_command_name_resolves_under_commands_package_and_command(tmp_path: Path, filename: str) -> None:
    expected = make_config(tmp_path, filename)
    assert command_config_path("dev", package="pkg", command="run", root=tmp_path) == expected


def test_component_name_resolves_under_components_package_and_kind(tmp_path: Path) -> None:
    expected = make_config(tmp_path, "glm.yaml", "components", "pkg", "model")
    assert component_config_path("glm", package="pkg", kind="model", root=tmp_path) == expected


def test_commands_and_components_never_find_each_other(tmp_path: Path) -> None:
    make_config(tmp_path, "dev.yaml", "components", "pkg", "run")
    with pytest.raises(ConfigError, match="no config named 'dev'"):
        command_config_path("dev", package="pkg", command="run", root=tmp_path)
    make_config(tmp_path, "glm.yaml", "commands", "pkg", "model")
    with pytest.raises(ConfigError, match="no config named 'glm'"):
        component_config_path("glm", package="pkg", kind="model", root=tmp_path)


def test_name_uses_the_local_root_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path))
    expected = make_config(tmp_path, "dev.yaml")
    assert command_config_path("dev", package="pkg", command="run") == expected.resolve()


@pytest.mark.parametrize("ref", ["./dev.yaml", "configs/dev", "dev.yaml", "/abs/dev.json", "dev.TOML"])
def test_paths_are_returned_as_given(tmp_path: Path, ref: str) -> None:
    assert command_config_path(ref, package="pkg", command="run", root=tmp_path) == Path(ref)
    assert component_config_path(ref, package="pkg", kind="model", root=tmp_path) == Path(ref)


def test_ambiguous_name_is_an_error(tmp_path: Path) -> None:
    make_config(tmp_path, "dev.yaml")
    make_config(tmp_path, "dev.json")
    with pytest.raises(ConfigError, match=r"ambiguous .*dev\.yaml, dev\.json"):
        command_config_path("dev", package="pkg", command="run", root=tmp_path)


def test_missing_name_lists_what_is_available(tmp_path: Path) -> None:
    make_config(tmp_path, "alpha.yaml")
    make_config(tmp_path, "beta.toml")
    make_config(tmp_path, "notes.txt")
    with pytest.raises(ConfigError, match=r"no config named 'dev' .*\(available: alpha, beta\)"):
        command_config_path("dev", package="pkg", command="run", root=tmp_path)


def test_missing_directory_says_so(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"no configs there yet"):
        component_config_path("dev", package="pkg", kind="model", root=tmp_path)


def test_other_commands_configs_are_not_found(tmp_path: Path) -> None:
    make_config(tmp_path, "dev.yaml", "commands", "pkg", "other")
    with pytest.raises(ConfigError, match="no config named 'dev'"):
        command_config_path("dev", package="pkg", command="run", root=tmp_path)


def test_data_dir_is_per_package_under_data(tmp_path: Path) -> None:
    assert data_dir("pkg", root=tmp_path) == tmp_path / "data" / "pkg"
    assert not (tmp_path / "data").exists()


class Part(BaseConfig):
    x: int


def test_a_component_reference_is_loaded_and_an_inline_one_kept(tmp_path: Path) -> None:
    make_config(tmp_path, "one.yaml", "components", "pkg", "part")
    assert resolve_component("one", Part, package="pkg", kind="part", root=tmp_path) == Part(x=1)
    inline = Part(x=2)
    assert resolve_component(inline, Part, package="pkg", kind="part", root=tmp_path) is inline
    with pytest.raises(ConfigError, match="no config named 'two'"):
        resolve_component("two", Part, package="pkg", kind="part", root=tmp_path)

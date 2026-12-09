from pathlib import Path

import pytest

from otter_core.errors import ConfigError, RootNotConfiguredError
from otter_core.paths import ROOT_ENV_VAR, resolve_root, root_dir

NO_ENV: dict[str, str] = {}


def make_project(directory: Path, otter_table: str = 'root = "local"') -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "pyproject.toml").write_text(f"[tool.otter]\n{otter_table}\n", encoding="utf-8")
    return directory


def test_pyproject_root_is_relative_to_the_pyproject(tmp_path: Path) -> None:
    project = make_project(tmp_path / "repo")
    resolved = resolve_root(cwd=project, environ=NO_ENV)
    assert resolved.path == (project / "local").resolve()
    assert resolved.source == str(project / "pyproject.toml")


def test_pyproject_found_from_a_subdirectory(tmp_path: Path) -> None:
    project = make_project(tmp_path / "repo")
    nested = project / "packages" / "thing" / "src"
    nested.mkdir(parents=True)
    assert resolve_root(cwd=nested, environ=NO_ENV).path == (project / "local").resolve()


def test_pyprojects_without_tool_otter_are_skipped(tmp_path: Path) -> None:
    project = make_project(tmp_path / "repo")
    package = project / "packages" / "thing"
    package.mkdir(parents=True)
    (package / "pyproject.toml").write_text('[project]\nname = "thing"\n', encoding="utf-8")
    assert resolve_root(cwd=package, environ=NO_ENV).path == (project / "local").resolve()


def test_absolute_pyproject_root(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    project = make_project(tmp_path / "repo", f'root = "{elsewhere}"')
    assert resolve_root(cwd=project, environ=NO_ENV).path == elsewhere.resolve()


def test_env_var_wins_over_pyproject(tmp_path: Path) -> None:
    project = make_project(tmp_path / "repo")
    resolved = resolve_root(cwd=project, environ={ROOT_ENV_VAR: str(tmp_path / "override")})
    assert resolved.path == (tmp_path / "override").resolve()
    assert resolved.source == ROOT_ENV_VAR


def test_relative_env_var_resolves_against_cwd(tmp_path: Path) -> None:
    resolved = resolve_root(cwd=tmp_path, environ={ROOT_ENV_VAR: "scratch"})
    assert resolved.path == (tmp_path / "scratch").resolve()


def test_empty_env_var_is_ignored(tmp_path: Path) -> None:
    project = make_project(tmp_path / "repo")
    assert resolve_root(cwd=project, environ={ROOT_ENV_VAR: ""}).source.endswith("pyproject.toml")


def test_unconfigured_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(RootNotConfiguredError, match=ROOT_ENV_VAR):
        resolve_root(cwd=tmp_path, environ=NO_ENV)


@pytest.mark.parametrize("otter_table", ['root = ""', "root = 3"])
def test_invalid_pyproject_root(tmp_path: Path, otter_table: str) -> None:
    project = make_project(tmp_path / "repo", otter_table)
    with pytest.raises(ConfigError, match="must be a non-empty string"):
        resolve_root(cwd=project, environ=NO_ENV)


def test_root_dir_creates_the_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path / "new" / "root"))
    path = root_dir()
    assert path.is_dir()
    assert path == (tmp_path / "new" / "root").resolve()

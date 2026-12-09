"""Workspace-wide contracts every package must meet. These cover new packages automatically."""

import tomllib
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from typing import Any

import cyclopts
import pytest

from otter_core.registry import CLI_GROUP, SCHEMA_GROUP
from otter_core.schemas import stale_schemas

REPO_ROOT = Path(__file__).parents[3]
ROOT_PYPROJECT = REPO_ROOT / "pyproject.toml"
CLI_ENTRY_POINTS = sorted(entry_points(group=CLI_GROUP), key=lambda ep: ep.name)


def top_level_package(ep: EntryPoint) -> str:
    return ep.value.split(":")[0].split(".")[0]


def import_linter_config() -> dict[str, Any]:
    config: dict[str, Any] = tomllib.loads(ROOT_PYPROJECT.read_text(encoding="utf-8"))["tool"]["importlinter"]
    return config


def test_at_least_one_package_cli_is_registered() -> None:
    assert CLI_ENTRY_POINTS


@pytest.mark.parametrize("ep", CLI_ENTRY_POINTS, ids=lambda ep: ep.name)
def test_cli_entry_point_is_a_cyclopts_app(ep: EntryPoint) -> None:
    assert isinstance(ep.load(), cyclopts.App)


@pytest.mark.parametrize("ep", CLI_ENTRY_POINTS, ids=lambda ep: ep.name)
def test_package_has_a_description(ep: EntryPoint) -> None:
    # The gateway shows it as the command's help in `otter --help`.
    assert ep.dist is not None and ep.dist.metadata["Summary"], f"set description in {ep.name}'s pyproject.toml"


@pytest.mark.parametrize("ep", CLI_ENTRY_POINTS, ids=lambda ep: ep.name)
def test_one_name_everywhere(ep: EntryPoint) -> None:
    # `otter <name>` == packages/<name>/ == otter-<name> == otter_<name> == local/<name>/
    name = ep.name
    assert ep.dist is not None and ep.dist.name == f"otter-{name}", "distribution must be named otter-<name>"
    assert top_level_package(ep) == f"otter_{name.replace('-', '_')}", "module must be named otter_<name>"
    assert (REPO_ROOT / "packages" / name / "pyproject.toml").is_file(), f"package must live in packages/{name}/"
    app = ep.load()
    assert isinstance(app, cyclopts.App) and name in app.name, f"cyclopts.App(name=...) must be {name!r}"


@pytest.mark.parametrize("ep", CLI_ENTRY_POINTS, ids=lambda ep: ep.name)
def test_package_with_cli_registers_its_config_schemas(ep: EntryPoint) -> None:
    config_entry_points = {cfg.name: cfg for cfg in entry_points(group=SCHEMA_GROUP)}
    assert ep.name in config_entry_points, f"add an {SCHEMA_GROUP} entry point named {ep.name!r}"
    assert top_level_package(config_entry_points[ep.name]) == top_level_package(ep)


@pytest.mark.parametrize("ep", CLI_ENTRY_POINTS, ids=lambda ep: ep.name)
def test_package_is_covered_by_import_linter(ep: EntryPoint) -> None:
    config = import_linter_config()
    package = top_level_package(ep)
    layered = {c for contract in config["contracts"] if contract["type"] == "layers" for c in contract["containers"]}
    assert package in config["root_packages"], f"add {package} to [tool.importlinter] root_packages"
    assert package in layered, f"add {package} to the layers contract's containers"


def test_schema_snapshots_are_current() -> None:
    stale = stale_schemas()
    assert not stale, "config models changed: run `uv run otter dev schemas` and commit the result"

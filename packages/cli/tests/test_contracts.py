"""Workspace-wide contracts every package must meet. They find packages from packages/*, so a new
package is covered as soon as it exists."""

import tomllib
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from typing import Any

import cyclopts
import pytest

from otter_core.actions import load_action
from otter_core.components import check, load_component, registered_factories
from otter_core.paths import ACTIONS_DIR, COMPONENTS_DIR
from otter_core.registry import CLI_GROUP, FACTORIES_GROUP, SCHEMA_GROUP
from otter_core.schemas import stale_schemas

REPO_ROOT = Path(__file__).parents[3]
ROOT_PYPROJECT = REPO_ROOT / "pyproject.toml"
FOUNDATIONS = ("core", "cli")
"""Packages that are the framework rather than built on it."""

PACKAGES = sorted(path.name for path in (REPO_ROOT / "packages").iterdir() if (path / "pyproject.toml").is_file())
BUILT_ON = [name for name in PACKAGES if name not in FOUNDATIONS]
REFERENCE_COMPONENTS = sorted((REPO_ROOT / "packages").glob(f"*/configs/{COMPONENTS_DIR}/**/*.yaml"))
REFERENCE_ACTIONS = sorted((REPO_ROOT / "packages").glob(f"*/configs/{ACTIONS_DIR}/**/*.yaml"))


def module(name: str) -> str:
    return f"otter_{name.replace('-', '_')}"


def pyproject(name: str) -> dict[str, Any]:
    data: dict[str, Any] = tomllib.loads((REPO_ROOT / "packages" / name / "pyproject.toml").read_text(encoding="utf-8"))
    return data


def group(name: str) -> dict[str, EntryPoint]:
    return {ep.name: ep for ep in entry_points(group=name)}


def import_linter_config() -> dict[str, Any]:
    config: dict[str, Any] = tomllib.loads(ROOT_PYPROJECT.read_text(encoding="utf-8"))["tool"]["importlinter"]
    return config


def relative(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT / "packages"))


@pytest.mark.parametrize("name", PACKAGES)
def test_one_name_everywhere(name: str) -> None:
    # packages/<name>/ == otter-<name> == otter_<name> == `<name>:` in references
    project = pyproject(name)["project"]
    assert project["name"] == f"otter-{name}", "distribution must be named otter-<name>"
    assert (REPO_ROOT / "packages" / name / "src" / module(name) / "__init__.py").is_file(), (
        f"module must be named {module(name)}"
    )
    assert project.get("description"), f"set description in {name}'s pyproject.toml"


@pytest.mark.parametrize("name", PACKAGES)
def test_entry_points_are_named_after_their_package(name: str) -> None:
    for group_name, points in pyproject(name)["project"].get("entry-points", {}).items():
        for point, value in points.items():
            assert point.partition(".")[0] == name, f"{group_name} entry point {point!r} must be named {name}[.<part>]"
            assert value.partition(":")[0].split(".")[0] == module(name), f"{point} must point into {module(name)}"


@pytest.mark.parametrize("name", BUILT_ON)
def test_a_package_registers_its_config_schemas(name: str) -> None:
    assert name in group(SCHEMA_GROUP), f"add an {SCHEMA_GROUP} entry point named {name!r}"


@pytest.mark.parametrize("name", [name for name in BUILT_ON if name in group(FACTORIES_GROUP)])
def test_factories_live_in_the_service_module(name: str) -> None:
    assert group(FACTORIES_GROUP)[name].value == f"{module(name)}.service"
    assert any(key.startswith(f"{name}:") for key in registered_factories()), f"{name} registers no @factory"


@pytest.mark.parametrize("name", [name for name in PACKAGES if name in group(CLI_GROUP)])
def test_a_package_cli_is_a_cyclopts_app_of_the_same_name(name: str) -> None:
    app = group(CLI_GROUP)[name].load()
    assert isinstance(app, cyclopts.App) and name in app.name, f"cyclopts.App(name=...) must be {name!r}"


@pytest.mark.parametrize("name", BUILT_ON)
def test_a_package_is_covered_by_import_linter(name: str) -> None:
    config = import_linter_config()
    package = module(name)
    assert package in config["root_packages"], f"add {package} to [tool.importlinter] root_packages"
    for contract in config["contracts"]:
        if contract["type"] == "layers":
            assert package in contract["containers"], f"add {package} to the layers contract's containers"
        elif "otter_core" in contract["source_modules"]:
            assert package in contract["forbidden_modules"], f"add {package} to {contract['name']!r}"


def test_only_packages_with_a_cli_are_named_as_cli_modules() -> None:
    clis = {f"{module(name)}.cli" for name in group(CLI_GROUP) if name not in FOUNDATIONS}
    named = {
        forbidden
        for contract in import_linter_config()["contracts"]
        for forbidden in contract.get("forbidden_modules", [])
        if forbidden.endswith(".cli")
    }
    assert named == clis


@pytest.mark.parametrize("path", REFERENCE_COMPONENTS, ids=relative)
def test_every_reference_component_checks(path: Path, references: Path) -> None:
    check(load_component(path, components_dir=references / COMPONENTS_DIR))


@pytest.mark.parametrize("path", REFERENCE_ACTIONS, ids=relative)
def test_every_reference_action_loads(path: Path, references: Path) -> None:
    load_action(path, actions_dir=references / ACTIONS_DIR, components_dir=references / COMPONENTS_DIR)


def test_schema_snapshots_are_current() -> None:
    stale = stale_schemas()
    assert not stale, "config models changed: run `uv run otter dev schemas` and commit the result"

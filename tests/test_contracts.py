"""Workspace-wide contracts every package must meet. They find packages from packages/*, so a new
package is covered as soon as it exists."""

import importlib
import tomllib
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).parents[1]
ROOT_PYPROJECT = REPO_ROOT / "pyproject.toml"
FOUNDATION = "core"
PACKAGES = sorted(path.name for path in (REPO_ROOT / "packages").iterdir() if (path / "pyproject.toml").is_file())
BUILT_ON = [name for name in PACKAGES if name != FOUNDATION]


def module(name: str) -> str:
    return f"otter_{name.replace('-', '_')}"


def pyproject(name: str) -> dict[str, Any]:
    data: dict[str, Any] = tomllib.loads((REPO_ROOT / "packages" / name / "pyproject.toml").read_text(encoding="utf-8"))
    return data


def import_linter_config() -> dict[str, Any]:
    config: dict[str, Any] = tomllib.loads(ROOT_PYPROJECT.read_text(encoding="utf-8"))["tool"]["importlinter"]
    return config


@pytest.mark.parametrize("name", PACKAGES)
def test_one_name_everywhere(name: str) -> None:
    # packages/<name>/ == otter-<name> == otter_<name>
    project = pyproject(name)["project"]
    assert project["name"] == f"otter-{name}", "distribution must be named otter-<name>"
    assert (REPO_ROOT / "packages" / name / "src" / module(name) / "__init__.py").is_file(), (
        f"module must be named {module(name)}"
    )
    assert project.get("description"), f"set description in {name}'s pyproject.toml"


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
        elif "otter_tools" in contract["source_modules"] and name.startswith("chat-"):
            assert package in contract["forbidden_modules"], f"add {package} to {contract['name']!r}"


@pytest.mark.parametrize("name", PACKAGES)
def test_a_package_exports_only_callables_it_defines_in_service(name: str) -> None:
    # components name factories as otter_<name>:<function>
    package = importlib.import_module(module(name))
    for exported in getattr(package, "__all__", []):
        value = getattr(package, exported)
        assert callable(value), f"{module(name)}.{exported} is exported but not callable"
        assert value.__module__ == f"{module(name)}.service", f"{module(name)}.{exported} must be defined in service.py"

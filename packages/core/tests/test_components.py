from pathlib import Path
from typing import Any

import pytest
from pydantic import JsonValue

from otter_core.components import Component, ComponentRef, resolve
from otter_core.config import BaseConfig, ConfigError


class Size(BaseConfig):
    width: int
    note: str = "default"
    inner: str | None = None


class Shape(BaseConfig):
    model: ComponentRef


def built(config: Size) -> str:
    return f"{config.width}px"


def expand(config: Size) -> Size:
    """Resolves the `inner` reference, as a package's own nested reference would be."""
    return config.model_copy(update={"inner": f"<{config.inner}>"}) if config.inner else config


REGISTRY: dict[str, Component[Any]] = {
    "paint.size": Component(Size, built, expand),
    "ink.size": Component(Size, built),
    "ink.colour": Component(Size, built),
}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for package in ("paint", "ink"):
        folder = tmp_path / "components" / package / "size"
        folder.mkdir(parents=True)
        (folder / "wide.yaml").write_text("width: 9\n", encoding="utf-8")
    (tmp_path / "components" / "paint" / "size" / "nested.yaml").write_text("width: 1\ninner: x\n", encoding="utf-8")
    return tmp_path


def test_a_reference_is_loaded_checked_and_built_by_its_package(root: Path) -> None:
    found = resolve("paint:wide", kind="size", registry=REGISTRY, root=root)
    assert (found.package, found.kind, found.config, found.built) == ("paint", "size", Size(width=9), "9px")
    assert found.inline() == {"paint": {"width": 9}}  # defaults left out, so it replays the same


def test_an_inline_component_is_checked_by_its_package(root: Path) -> None:
    assert resolve({"ink": {"width": 3}}, kind="size", registry=REGISTRY, root=root).built == "3px"
    with pytest.raises(ConfigError, match="(?s)inline ink size: .*width"):
        resolve({"ink": {"height": 3}}, kind="size", registry=REGISTRY, root=root)


def test_the_package_resolves_nested_references_before_building(root: Path) -> None:
    found = resolve("paint:nested", kind="size", registry=REGISTRY, root=root)
    assert found.inline() == {"paint": {"width": 1, "inner": "<x>"}}


@pytest.mark.parametrize(
    ("ref", "message"),
    [
        ("wide", r"size 'wide' must say which package builds it, as <package>:wide; did you mean ink:wide or paint:wide\?"),
        ("thin", r"size 'thin' must say .*; packages that build them: ink, paint"),
        ("glue:wide", r"package 'glue' builds no size components; packages that do: ink, paint"),
        ("paint:thin", r"no config named 'thin' in .*components/paint/size \(available: nested, wide\)"),
    ],
)
def test_mistakes_say_what_exists(root: Path, ref: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        resolve(ref, kind="size", registry=REGISTRY, root=root)


@pytest.mark.parametrize("value", [{}, {"paint": {}, "ink": {}}])
def test_an_inline_component_names_exactly_one_package(value: dict[str, dict[str, JsonValue]]) -> None:
    with pytest.raises(ValueError, match="one key, the package that builds it"):
        Shape.model_validate({"model": value})

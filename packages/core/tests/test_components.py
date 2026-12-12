import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Annotated

import pytest
from pydantic import Field

from otter_core.components import (
    BuildContext,
    Built,
    ComponentNode,
    Factory,
    build,
    check,
    collect_factories,
    component_schema,
    factory,
    load_component,
    to_record,
)
from otter_core.config import AbsolutePath, BaseConfig, ConfigError


class Greeter:
    def __init__(self, word: str, punctuation: str) -> None:
        self.word = word
        self.punctuation = punctuation

    def greet(self, name: str) -> str:
        return f"{self.word}, {name}{self.punctuation}"


@factory
def greeter(
    word: Annotated[str, Field(min_length=1, description="The greeting word.")] = "Hello",
    punctuation: str = "!",
) -> Greeter:
    """Greets people."""
    return Greeter(word, punctuation)


@factory
def chorus(singers: Annotated[list[Built[Greeter]], Field(min_length=1)], name: str) -> list[str]:
    return [singer.greet(name) for singer in singers]


@factory
async def folder(name: str, *, context: BuildContext) -> Path:
    return context.data_dir("test") / name


class Settings(BaseConfig):
    level: int = 1


@factory
def odd_names(copy: int, settings: Settings, path: AbsolutePath | None = None) -> dict[str, object]:
    return {"copy": copy, "settings": settings, "path": path}


REGISTRY = {
    f"test:{function.__name__}": Factory(f"test:{function.__name__}", function)
    for function in (greeter, chorus, folder, odd_names)
}


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def components(tmp_path: Path) -> Path:
    root = tmp_path / "components"
    write(root / "people" / "loud.yaml", "component: test:greeter\nconfig: {word: HEY, punctuation: '!!'}\n")
    write(root / "people" / "plain.yaml", "component: test:greeter\n")
    return root


async def built(node: ComponentNode, tmp_path: Path) -> object:
    return await build(check(node, REGISTRY), BuildContext(root=tmp_path))


async def test_a_reference_names_a_file_by_its_path_below_the_components_folder(components: Path, tmp_path: Path) -> None:
    node = load_component("people:loud", components_dir=components)
    assert (node.factory, node.config) == ("test:greeter", {"word": "HEY", "punctuation": "!!"})
    instance = await built(node, tmp_path)
    assert isinstance(instance, Greeter) and instance.greet("otter") == "HEY, otter!!"


async def test_defaults_come_from_the_factory(components: Path, tmp_path: Path) -> None:
    instance = await built(load_component("people:plain", components_dir=components), tmp_path)
    assert isinstance(instance, Greeter) and instance.greet("otter") == "Hello, otter!"


async def test_components_inside_components_by_reference_and_inline(components: Path, tmp_path: Path) -> None:
    write(
        components / "choir.yaml",
        "component: test:chorus\n"
        "config:\n"
        "  name: otter\n"
        "  singers:\n"
        "    - !component people:loud\n"
        "    - !component {component: test:greeter, config: {word: Hi}}\n",
    )
    assert await built(load_component("choir", components_dir=components), tmp_path) == ["HEY, otter!!", "Hi, otter!"]


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("choir.json", json.dumps({"component": "test:chorus", "config": {"name": "o", "singers": [{"!component": "people:plain"}]}})),
        ("choir.toml", 'component = "test:chorus"\n[config]\nname = "o"\nsingers = [{"!component" = "people:plain"}]\n'),
        ("choir.yaml", "component: test:chorus\nconfig: {name: o, singers: [{'!component': people:plain}]}\n"),
    ],
)
async def test_the_tag_as_a_one_key_mapping_in_any_format(components: Path, tmp_path: Path, name: str, text: str) -> None:
    node = load_component(write(tmp_path / name, text), components_dir=components)
    assert await built(node, tmp_path) == ["Hello, o!"]


async def test_each_component_is_a_fresh_instance(components: Path, tmp_path: Path) -> None:
    write(components / "two.yaml", "component: test:chorus\nconfig: {name: o, singers: [!component people:plain, !component people:plain]}\n")
    plan = check(load_component("two", components_dir=components), REGISTRY)
    singers = plan.arguments["singers"]
    assert isinstance(singers, list) and len(singers) == 2 and singers[0] is not singers[1]


async def test_the_context_comes_from_the_framework_not_the_config(tmp_path: Path) -> None:
    node = load_component(write(tmp_path / "f.yaml", "component: test:folder\nconfig: {name: x}\n"), components_dir=tmp_path)
    assert await built(node, tmp_path) == tmp_path / "data" / "test" / "x"
    bad = load_component(write(tmp_path / "g.yaml", "component: test:folder\nconfig: {name: x, context: y}\n"), components_dir=tmp_path)
    with pytest.raises(ConfigError, match="context"):
        check(bad, REGISTRY)


async def test_parameters_named_like_model_attributes_and_typed_by_config_models(tmp_path: Path) -> None:
    text = "component: test:odd_names\nconfig: {copy: 2, settings: {level: 3}, path: /abs}\n"
    result = await built(load_component(write(tmp_path / "o.yaml", text), components_dir=tmp_path), tmp_path)
    assert result == {"copy": 2, "settings": Settings(level=3), "path": Path("/abs")}


def test_relative_paths_are_refused(tmp_path: Path) -> None:
    node = load_component(write(tmp_path / "o.yaml", "component: test:odd_names\nconfig: {copy: 1, settings: {}, path: rel}\n"), components_dir=tmp_path)
    with pytest.raises(ConfigError, match="must be an absolute path"):
        check(node, REGISTRY)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("component: test:greeter\nconfig: {word: ''}\n", r"(?s)o\.yaml.*1 validation error for test:greeter.*word"),
        ("component: test:greeter\nconfig: {colour: red}\n", "colour"),
        ("component: test:greter\n", "no factory 'test:greter'; did you mean test:greeter"),
        ("component: test:chorus\nconfig: {name: o, singers: [people:plain]}\n", "expected a component"),
    ],
)
def test_checking_names_the_file_and_the_problem(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        check(load_component(write(tmp_path / "o.yaml", text), components_dir=tmp_path), REGISTRY)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("config: {}\n", "must name a factory as <package>:<factory>"),
        ("component: greeter\n", "must name a factory"),
        ("component: test:greeter\nsettings: {}\n", "unknown keys settings"),
        ("component: test:greeter\nconfig: [1]\n", "must be a mapping"),
        ("component: test:chorus\nconfig: {singers: [!component [a]]}\n", "takes a reference or a mapping"),
    ],
)
def test_malformed_component_files(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_component(write(tmp_path / "o.yaml", text), components_dir=tmp_path)


def test_a_missing_reference_shows_what_is_there(components: Path) -> None:
    with pytest.raises(ConfigError, match=r"no component 'people:lowd'.*there: people:loud, people:plain"):
        load_component("people:lowd", components_dir=components)
    with pytest.raises(ConfigError, match=r"there: choir:\.\.\.|there: people:\.\.\."):
        load_component("nobody", components_dir=components)


def test_references_are_checked(components: Path) -> None:
    for bad in ("people:..:loud", "people::loud", "people/loud:x"):
        with pytest.raises(ConfigError):
            load_component(bad, components_dir=components)


def test_one_file_per_reference(components: Path) -> None:
    write(components / "people" / "loud.json", "{}")
    with pytest.raises(ConfigError, match="ambiguous"):
        load_component("people:loud", components_dir=components)


def test_components_that_refer_to_each_other_are_refused(tmp_path: Path) -> None:
    write(tmp_path / "a.yaml", "component: test:chorus\nconfig: {name: o, singers: [!component b]}\n")
    write(tmp_path / "b.yaml", "component: test:chorus\nconfig: {name: o, singers: [!component a]}\n")
    with pytest.raises(ConfigError, match="cycle"):
        load_component("a", components_dir=tmp_path)


def test_the_record_holds_every_component_in_full_and_no_file_names(components: Path) -> None:
    write(components / "choir.yaml", "component: test:chorus\nconfig: {name: o, singers: [!component people:loud]}\n")
    record = to_record(load_component("choir", components_dir=components))
    assert record == {
        "component": "test:chorus",
        "config": {
            "name": "o",
            "singers": [{"!component": {"component": "test:greeter", "config": {"word": "HEY", "punctuation": "!!"}}}],
        },
    }


def test_the_component_schema_is_the_factorys_signature() -> None:
    schema = component_schema(REGISTRY["test:chorus"])
    assert schema["properties"]["component"] == {"const": "test:chorus"}
    singers = schema["properties"]["config"]["properties"]["singers"]
    assert "!component" in singers["items"]["description"]
    greeter_schema = component_schema(REGISTRY["test:greeter"])
    assert greeter_schema["description"] == "Greets people."
    assert greeter_schema["properties"]["config"]["properties"]["word"]["description"] == "The greeting word."
    assert "$defs" in component_schema(REGISTRY["test:odd_names"])  # hoisted for Settings


def test_a_package_registers_the_factories_its_module_defines() -> None:
    module = ModuleType("pkg_factories")

    def made() -> int:
        return 1

    made.__module__ = module.__name__
    module.made = factory(made)  # type: ignore[attr-defined]
    module.borrowed = greeter  # type: ignore[attr-defined]  # defined elsewhere: not this package's
    module.plain = lambda: 2  # type: ignore[attr-defined]
    found: dict[str, Callable[..., object]] = {key: each.function for key, each in collect_factories("pkg", module).items()}
    assert found == {"pkg:made": made}

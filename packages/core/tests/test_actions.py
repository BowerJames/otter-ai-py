from collections.abc import AsyncGenerator, Generator
from pathlib import Path

import pytest

from otter_core.actions import Action, invoke, load_action, observe, prepare, to_record
from otter_core.components import BuildContext, Factory, factory
from otter_core.config import ConfigError


class Counter:
    """A stateful instance: what it returns depends on what was done to it before."""

    label = "not a method"

    def __init__(self) -> None:
        self.count = 0

    def add(self, by: int = 1) -> int:
        self.count += by
        return self.count

    def __len__(self) -> int:
        return self.count

    def _secret(self) -> None: ...


@factory
def counter() -> Counter:
    return Counter()


REGISTRY = {"test:counter": Factory("test:counter", counter)}


def action(method: str, **args: object) -> Action:
    return Action(method=method, args=dict(args), origin="a.yaml")


async def call(instance: object, act: Action, tmp_path: Path) -> object:
    return await observe(await invoke(prepare(instance, act, REGISTRY), BuildContext(root=tmp_path)), lambda _: None)


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


async def test_a_sequence_of_actions_on_one_instance_shows_its_state(tmp_path: Path) -> None:
    instance = Counter()
    assert [await call(instance, action("add", by=2), tmp_path) for _ in range(3)] == [2, 4, 6]
    assert await call(instance, action("__len__"), tmp_path) == 6  # dunder methods are public


async def test_call_on_something_called_directly(tmp_path: Path) -> None:
    def double(value: int) -> int:
        return value * 2

    assert await call(double, action("__call__", value=4), tmp_path) == 8


@pytest.mark.parametrize(
    ("act", "message"),
    [
        (action("_secret"), "private"),
        (action("subtract"), "has no method 'subtract': methods are add"),
        (action("label"), "is an attribute, not a method"),
        (action("__call__"), "can't be called"),
        (action("add", by="many"), "by"),
        (action("add", amount=1), "amount"),
    ],
)
def test_an_action_must_fit_the_instance(act: Action, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        prepare(Counter(), act, REGISTRY)


async def test_arguments_that_take_components_are_built_for_the_call(tmp_path: Path) -> None:
    from otter_core.components import Built

    def total(counters: list[Built[Counter]]) -> int:
        return sum(each.add() for each in counters)

    components = tmp_path / "components"
    write(components / "c.yaml", "component: test:counter\n")
    path = write(tmp_path / "actions" / "sum.yaml", "method: __call__\nargs:\n  counters: [!component c, !component c]\n")
    loaded = load_action(path, actions_dir=tmp_path / "actions", components_dir=components)
    assert await call(total, loaded, tmp_path) == 2
    assert to_record(loaded) == {
        "method": "__call__",
        "args": {"counters": [{"!component": {"component": "test:counter", "config": {}}}] * 2},
    }


def test_action_files(tmp_path: Path) -> None:
    write(tmp_path / "actions" / "counter" / "add-two.yaml", "method: add\nargs: {by: 2}\n")
    loaded = load_action("counter:add-two", actions_dir=tmp_path / "actions", components_dir=tmp_path)
    assert (loaded.method, loaded.args) == ("add", {"by": 2})
    for text, message in [("args: {}\n", "`method` must name"), ("method: add\nextra: 1\n", "unknown keys extra"), ("method: add\nargs: [1]\n", "mapping")]:
        with pytest.raises(ConfigError, match=message):
            load_action(write(tmp_path / "bad.yaml", text), actions_dir=tmp_path, components_dir=tmp_path)


async def collect(returned: object) -> tuple[list[object], object]:
    items: list[object] = []
    result = await observe(returned, items.append)
    return items, result


async def test_a_value_is_the_result_even_a_list() -> None:
    assert await collect([1, 2]) == ([], [1, 2])
    assert await collect(None) == ([], None)


async def test_an_awaitable_is_awaited_and_what_it_gives_observed() -> None:
    async def later() -> object:
        async def stream() -> AsyncGenerator[int]:
            yield 1

        return stream()

    assert await collect(later()) == ([1], None)


async def test_an_async_stream_is_iterated_and_closed() -> None:
    closed: list[bool] = []

    async def stream() -> AsyncGenerator[int]:
        try:
            yield 1
            yield 2
        finally:
            closed.append(True)

    assert await collect(stream()) == ([1, 2], None)
    assert closed == [True]


async def test_a_generator_is_iterated_and_its_return_value_is_the_result() -> None:
    def generate() -> Generator[str, None, int]:
        yield "a"
        yield "b"
        return 2

    assert await collect(generate()) == (["a", "b"], 2)


async def test_an_exception_while_iterating_comes_after_the_items_before_it() -> None:
    items: list[object] = []

    async def stream() -> AsyncGenerator[int]:
        yield 1
        raise RuntimeError("broke")

    with pytest.raises(RuntimeError, match="broke"):
        await observe(stream(), items.append)
    assert items == [1]

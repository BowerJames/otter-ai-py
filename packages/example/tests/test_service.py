import io
from pathlib import Path

from otter_core.components import check, load_component
from otter_core.paths import COMPONENTS_DIR
from otter_core.runner import run_component
from otter_example.config import Style
from otter_example.service import greeter


async def test_greet_repeats_and_counts() -> None:
    instance = greeter("otter", Style(punctuation="."))
    assert await instance.greet(times=2) == ["Hello, otter.", "Hello, otter."]
    assert instance.greeted() == 2


async def test_a_run_of_the_reference_component(references: Path) -> None:
    out = io.StringIO()
    await run_component(
        "example:otter",
        ["example:greet-twice", "example:greeted"],
        root=references,
        runs=None,
        argv=[],
        as_json=False,
        out=out,
        err=io.StringIO(),
    )
    assert out.getvalue().splitlines() == ['["Hi, otter!", "Hi, otter!"]', "2"]


def test_the_reference_component_checks(references: Path) -> None:
    check(load_component(Path(__file__).parents[1] / "configs" / "components" / "otter.yaml", components_dir=references / COMPONENTS_DIR))

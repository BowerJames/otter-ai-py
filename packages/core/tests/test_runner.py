import io
import json
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest

from otter_core.components import Factory, factory
from otter_core.config import ConfigError
from otter_core.errors import OtterError
from otter_core.paths import ACTIONS_DIR, COMPONENTS_DIR
from otter_core.runner import run_component


class Tally:
    def __init__(self, start: int) -> None:
        self.total = start
        self.closed = False

    def add(self, by: int) -> int:
        self.total += by
        return self.total

    async def count_to(self, end: int) -> AsyncGenerator[int]:
        for number in range(self.total + 1, end + 1):
            yield number

    def thing(self) -> object:
        return object()

    def fail(self) -> None:
        raise OtterError("refused")

    async def aclose(self) -> None:
        self.closed = True


BUILT: list[Tally] = []


@factory
def tally(start: int = 0) -> Tally:
    BUILT.append(Tally(start))
    return BUILT[-1]


@factory
def broken() -> Tally:
    raise OtterError("cannot build")


REGISTRY = {"test:tally": Factory("test:tally", tally), "test:broken": Factory("test:broken", broken)}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for path, text in {
        f"{COMPONENTS_DIR}/tally.yaml": "component: test:tally\nconfig: {start: 1}\n",
        f"{COMPONENTS_DIR}/broken.yaml": "component: test:broken\n",
        f"{ACTIONS_DIR}/add.yaml": "method: add\nargs: {by: 2}\n",
        f"{ACTIONS_DIR}/count.yaml": "method: count_to\nargs: {end: 4}\n",
        f"{ACTIONS_DIR}/thing.yaml": "method: thing\n",
        f"{ACTIONS_DIR}/fail.yaml": "method: fail\n",
        f"{ACTIONS_DIR}/missing.yaml": "method: subtract\n",
    }.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    return tmp_path


async def run(root: Path, component: str, actions: list[str], *, as_json: bool = False, record: bool = True) -> tuple[list[dict[str, object]], str, str]:
    out, err = io.StringIO(), io.StringIO()
    runs = root / "runs" if record else None
    try:
        await run_component(
            component, actions, root=root, runs=runs, argv=["otter", component], as_json=as_json, out=out, err=err, registry=REGISTRY
        )
    finally:
        files = sorted((root / "runs").glob("*.jsonl")) if record else []
        lines = [json.loads(line) for line in files[-1].read_text().splitlines()] if files else []
    return lines, out.getvalue(), err.getvalue()


async def test_one_build_then_the_actions_in_order(root: Path) -> None:
    lines, out, err = await run(root, "tally", ["add", "count", "add"])

    assert [line["kind"] for line in lines] == [
        "run", "component", "action", "action", "action", "built",
        "start", "result", "start", "item", "result", "start", "result", "end",
    ]  # fmt: skip
    assert out.splitlines() == ["3", "4", "5"]  # add: 3; count on from 3 to 4: one item; add: 5
    assert lines[1] == {"kind": "component", "component": "test:tally", "config": {"start": 1}}
    assert lines[2] == {"kind": "action", "action": 1, "method": "add", "args": {"by": 2}}
    assert lines[-1]["status"] == "ok"
    assert "[action 2: count · count_to]" in err and "[run ok:" in err
    assert BUILT[-1].closed


async def test_an_action_error_is_recorded_and_stops_the_run(root: Path) -> None:
    with pytest.raises(OtterError, match="refused"):
        await run(root, "tally", ["add", "fail", "add"])
    lines = [json.loads(line) for line in next((root / "runs").glob("*.jsonl")).read_text().splitlines()]
    error = next(line for line in lines if line["kind"] == "error")
    assert (error["action"], error["type"], error["message"]) == (2, "OtterError", "refused")
    assert [line["kind"] for line in lines].count("start") == 2
    assert lines[-1] == {**lines[-1], "status": "error", "error": "refused"}
    assert BUILT[-1].closed  # closed even after an error


async def test_a_build_error_is_recorded_with_no_action(root: Path) -> None:
    with pytest.raises(OtterError, match="cannot build"):
        await run(root, "broken", ["add"])
    lines = [json.loads(line) for line in next((root / "runs").glob("*.jsonl")).read_text().splitlines()]
    assert [line["kind"] for line in lines] == ["run", "component", "action", "error", "end"]
    assert lines[3]["action"] is None


async def test_an_action_that_does_not_fit_fails_before_any_action_runs(root: Path) -> None:
    with pytest.raises(ConfigError, match="no method 'subtract'"):
        await run(root, "tally", ["add", "missing"])
    lines = [json.loads(line) for line in next((root / "runs").glob("*.jsonl")).read_text().splitlines()]
    assert "start" not in [line["kind"] for line in lines]
    assert next(line for line in lines if line["kind"] == "error")["action"] == 2


async def test_mistakes_in_files_stop_before_a_run_starts(root: Path) -> None:
    with pytest.raises(ConfigError, match="no action 'nope'"):
        await run(root, "tally", ["nope"])
    assert not (root / "runs").exists()


async def test_a_value_that_is_not_json_is_kept_as_its_repr(root: Path) -> None:
    lines, out, _ = await run(root, "tally", ["thing"])
    result = next(line for line in lines if line["kind"] == "result")
    assert result["value"] is None and str(result["repr"]).startswith("<object object")
    assert out.startswith("<object object")


async def test_json_prints_every_line_of_the_run(root: Path) -> None:
    lines, out, _ = await run(root, "tally", ["add"], as_json=True)
    assert [json.loads(line) for line in out.splitlines()] == lines


async def test_without_recording_the_run_still_prints(root: Path) -> None:
    _, out, err = await run(root, "tally", ["add"], record=False)
    assert out == "3\n" and "[run" not in err
    assert not (root / "runs").exists()


async def test_a_component_given_as_a_path(root: Path) -> None:
    _, out, _ = await run(root, str(root / COMPONENTS_DIR / "tally.yaml"), [str(root / ACTIONS_DIR / "add.yaml")])
    assert out == "3\n"

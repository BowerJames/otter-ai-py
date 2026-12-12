"""The agent factory as a component: built from other packages' components, acted on with `run`."""

import io
import json
from pathlib import Path

import pytest

from otter_agent_loop.service import AgentLoopError
from otter_core.components import check, load_component
from otter_core.config import ConfigError
from otter_core.paths import ACTIONS_DIR, COMPONENTS_DIR
from otter_core.runner import run_component

REFERENCE_COMPONENTS = sorted((Path(__file__).parents[1] / "configs" / COMPONENTS_DIR).rglob("*.yaml"))


async def lines(root: Path, component: str, actions: list[str]) -> list[dict[str, object]]:
    out = io.StringIO()
    try:
        await run_component(component, actions, root=root, runs=root / "runs", argv=[], as_json=False, out=out, err=io.StringIO())
    finally:
        found = list((root / "runs").glob("*.jsonl"))
    (path,) = found
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("path", REFERENCE_COMPONENTS, ids=lambda path: path.name)
def test_reference_components_check(references: Path, path: Path) -> None:
    check(load_component(path, components_dir=references / COMPONENTS_DIR))


async def test_a_scripted_agent_runs_repeatably(references: Path) -> None:
    for _ in range(2):  # each run builds the agent, and so its scripted model, afresh
        written = await lines(references, "agent-loop:agent:scripted-tour", ["agent-loop:ask-packages"])
        (references / "runs" / next(p.name for p in (references / "runs").glob("*.jsonl"))).unlink()

        items = [line["value"] for line in written if line["kind"] == "item"]
        types = [item["type"] for item in items]  # type: ignore[index]
        assert types.count("turn") == 3 and types.count("tool_result") == 3
        assert items[-1] == {**items[-1], "type": "done", "reason": "answered", "turns": 3}  # type: ignore[dict-item]
        transcript = next(item for item in items if item["type"] == "transcript")  # type: ignore[index]
        assert [message["role"] for message in transcript["messages"]] == [  # type: ignore[index]
            "user", "assistant", "tool", "assistant", "tool", "tool", "assistant",
        ]  # fmt: skip


async def test_the_model_must_be_callable(references: Path) -> None:
    (references / COMPONENTS_DIR / "odd.yaml").write_text(
        "component: agent-loop:agent\nconfig:\n  model: !component example:otter\n"
    )
    with pytest.raises(AgentLoopError, match="the model must be callable, not Greeter"):
        await lines(references, "odd", ["agent-loop:ask-packages"])


async def test_a_run_needs_a_conversation(references: Path) -> None:
    (references / ACTIONS_DIR / "empty.yaml").write_text("method: run\nargs: {messages: []}\n")
    with pytest.raises(ConfigError, match="messages"):
        await lines(references, "agent-loop:agent:scripted-tour", ["empty"])

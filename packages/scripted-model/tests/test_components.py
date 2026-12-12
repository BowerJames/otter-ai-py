"""The package's factories as components: the tracked reference configs, built and acted on
through the framework, as `otter <component> run --action ...` does."""

import io
import json
from pathlib import Path

import pytest

from otter_core.components import check, load_component
from otter_core.config import ConfigError
from otter_core.paths import COMPONENTS_DIR
from otter_core.runner import run_component
from otter_scripted_model.service import ScriptedModelError

PLAY = "scripted-model:play"


async def run(root: Path, component: str, actions: list[str]) -> tuple[list[dict[str, object]], str]:
    out, err = io.StringIO(), io.StringIO()
    runs = root / "runs"
    try:
        await run_component(component, actions, root=root, runs=runs, argv=["otter"], as_json=False, out=out, err=err)
    finally:
        files = list(runs.glob("*.jsonl"))
    assert len(files) == 1
    return [json.loads(line) for line in files[0].read_text().splitlines()], out.getvalue()


def texts(lines: list[dict[str, object]]) -> dict[int, str]:
    """The text each action's call streamed, by action."""
    played: dict[int, str] = {}
    for line in lines:
        value = line.get("value")
        if line["kind"] == "item" and isinstance(value, dict) and value["type"] == "text":
            number = line["action"]
            assert isinstance(number, int)
            played[number] = played.get(number, "") + str(value["text"])
    return played


async def test_a_scripted_stream_plays_call_n_from_stream_n(references: Path) -> None:
    lines, out = await run(references, "scripted-model:scripted-stream:repo-tour", [PLAY] * 3)

    played = texts(lines)
    assert played[2] == "Let me read the workspace settings."
    assert played[3].startswith("The repository is a uv workspace")
    assert [line["kind"] for line in lines][:6] == ["run", "component", "action", "action", "action", "built"]
    assert lines[-1]["kind"] == "end" and lines[-1]["status"] == "ok"
    assert '"type": "finish", "reason": "tool_calls"' in out


async def test_a_call_past_the_last_stream_is_observed_and_stops_the_run(references: Path) -> None:
    with pytest.raises(ScriptedModelError, match="call 4 of a scripted stream with 3 streams"):
        await run(references, "scripted-model:scripted-stream:repo-tour", [PLAY] * 4)

    lines = [json.loads(line) for path in (references / "runs").glob("*.jsonl") for line in path.read_text().splitlines()]
    error = next(line for line in lines if line["kind"] == "error")
    assert error["action"] == 4 and error["type"] == "ScriptedModelError"
    assert lines[-1]["status"] == "error"


async def test_after_last_repeat_shows_over_a_sequence_of_actions(references: Path) -> None:
    lines, _ = await run(references, "scripted-model:scripted-stream:edge-cases", [PLAY] * 4)

    played = texts(lines)
    assert played[2] == played[3] == played[4] == "I could not read those files."
    items = [line["value"] for line in lines if line["kind"] == "item"]
    finishes = [item for item in items if isinstance(item, dict) and item["type"] == "finish"]
    assert [finish["provider_reason"] for finish in finishes] == ["tool_calls", "max_tokens", "max_tokens", "max_tokens"]


async def test_the_run_file_holds_the_component_in_full_without_file_names(references: Path) -> None:
    lines, _ = await run(references, "scripted-model:scripted-stream:edge-cases", [PLAY])

    component = lines[1]
    assert component["component"] == "scripted-model:scripted_stream"
    streams = component["config"]["streams"]  # type: ignore[index]
    assert [stream["!component"]["component"] for stream in streams] == ["scripted-model:fixed_stream"] * 2
    assert streams[1]["!component"]["config"]["events"][-1]["provider_reason"] == "max_tokens"
    assert "fixed-stream" not in json.dumps(component)  # no references to files that can change
    assert lines[2] == {"kind": "action", "action": 1, "method": "__call__", "args": {"system_message": None, "messages": []}}


async def test_the_recorded_component_builds_the_same_stream(references: Path, tmp_path: Path) -> None:
    lines, _ = await run(references, "scripted-model:scripted-stream:edge-cases", [PLAY, PLAY])
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps({key: lines[1][key] for key in ("component", "config")}))
    (references / "runs" / next(p.name for p in (references / "runs").glob("*.jsonl"))).unlink()

    again, _ = await run(references, str(replay), [PLAY, PLAY])

    assert texts(again) == texts(lines)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"events": []}, "at least 1 item"),
        ({"events": [{"type": "speech", "text": "x"}]}, "speech"),
        ({"events": [{"type": "text", "text": "x"}], "extra": 1}, "extra"),
    ],
)
def test_fixed_stream_arguments_are_checked(tmp_path: Path, config: dict[str, object], message: str) -> None:
    path = tmp_path / "stream.json"
    path.write_text(json.dumps({"component": "scripted-model:fixed_stream", "config": config}))
    with pytest.raises(ConfigError, match=message):
        check(load_component(path, components_dir=tmp_path))


def test_a_scripted_stream_takes_components_not_data(tmp_path: Path) -> None:
    path = tmp_path / "script.yaml"
    path.write_text("component: scripted-model:scripted_stream\nconfig:\n  streams: [give-up]\n")
    with pytest.raises(ConfigError, match="expected a component"):
        check(load_component(path, components_dir=tmp_path))


REFERENCE_COMPONENTS = sorted((Path(__file__).parents[1] / "configs" / COMPONENTS_DIR).rglob("*.yaml"))


@pytest.mark.parametrize("path", REFERENCE_COMPONENTS, ids=lambda path: f"{path.parent.name}/{path.name}")
def test_reference_components_check(references: Path, path: Path) -> None:
    check(load_component(path, components_dir=references / COMPONENTS_DIR))

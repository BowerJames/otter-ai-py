import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from otter_core.config import ConfigError, load_config
from otter_core.paths import ROOT_ENV_VAR
from otter_core.runs.recorder import RECORD_ENV_VAR
from otter_scripted_model.cli import MODEL_COMPONENT, PACKAGE, app
from otter_scripted_model.config import FixedStreamConfig, PlayConfig, ScriptedStreamConfig
from otter_scripted_model.events import PlayEvent
from otter_scripted_model.service import ScriptedModelError, build_scripted_stream

CONFIGS = Path(__file__).parents[1] / "configs"

HELLO = """events:
  - {type: text, text: Hello.}
  - type: message
    message: {role: assistant, content: [{type: text, text: Hello.}]}
  - {type: finish, reason: stop, provider_reason: stop}
"""
CUT_SHORT = "events:\n  - {type: reasoning, text: thinking}\n  - {type: text, text: half a sent}\n"


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path))
    files = {
        "components/scripted-model/fixed-stream/hello.yaml": HELLO,
        "components/scripted-model/fixed-stream/cut-short.yaml": CUT_SHORT,
        "components/scripted-model/model/greet.yaml": "streams: [hello, cut-short]\n",
        "commands/scripted-model/play/greet.yaml": "model: greet\n",
        "commands/scripted-model/play/too-many.yaml": "model: greet\ncalls: 3\n",
        "commands/scripted-model/play/inline.yaml": f"model:\n  streams: [{{events: [{{type: text, text: Hi}}]}}]\n  after_last: repeat\ncalls: 2\n",
        "commands/scripted-model/play/lost.yaml": "model: {streams: [gone]}\n",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


async def run(*args: str) -> None:
    await app.run_async(list(args), result_action="return_value")


async def test_play_prints_each_call(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    await run("play", "greet")
    captured = capsys.readouterr()
    assert captured.out == "Hello.\nhalf a sent\n"  # the cut-short stream's open line is ended
    assert captured.err == (
        "[call 1]\n[finish: stop (stop)]\n[call 2]\n[reasoning]\nthinking\n[/reasoning]\n"
    )


async def test_json_prints_every_event(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    await run("play", "greet", "--json")
    adapter = TypeAdapter(PlayEvent)
    events = [adapter.validate_json(line) for line in capsys.readouterr().out.splitlines()]
    assert [event.type for event in events] == ["call", "text", "message", "finish", "call", "reasoning", "text"]


async def test_an_inline_script_and_calls(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    await run("play", "inline")
    assert capsys.readouterr().out == "Hi\nHi\n"


async def test_a_call_past_the_last_stream_is_an_error(root: Path) -> None:
    with pytest.raises(ScriptedModelError, match=r"call 3 of a scripted stream with 2 fixed streams"):
        await run("play", "too-many")


async def test_a_missing_fixed_stream_is_named(root: Path) -> None:
    with pytest.raises(ConfigError, match=r"no config named 'gone' .*fixed-stream \(available: cut-short, hello\)"):
        await run("play", "lost")


async def test_the_record_holds_the_events_played(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(RECORD_ENV_VAR, "1")
    await run("play", "greet")
    [run_dir] = (root / "runs" / PACKAGE / "play").iterdir()
    recorded = json.loads((run_dir / "config.json").read_text())
    assert recorded["model"]["streams"][0]["events"][0] == {"type": "text", "text": "Hello."}
    assert len((run_dir / "events.jsonl").read_text().splitlines()) == 7
    (root / "commands" / PACKAGE / "play" / "replay.json").write_text(json.dumps(recorded), encoding="utf-8")
    await run("play", "replay")  # the record plays on its own


async def test_the_model_component_resolves_names_and_builds_a_model(root: Path) -> None:
    config = MODEL_COMPONENT.resolve(ScriptedStreamConfig(streams=["hello"]))
    assert isinstance(config.streams[0], FixedStreamConfig)
    assert MODEL_COMPONENT.build is build_scripted_stream
    model = build_scripted_stream(config)
    events = [event async for event in model(system_message=None, messages=[], tools=[])]
    assert events == config.streams[0].events


# --- the tracked reference configs ----------------------------------------------------------------


def references(kind: str) -> list[Path]:
    return sorted((CONFIGS / kind).iterdir())


@pytest.mark.parametrize("path", references("components/fixed-stream"), ids=lambda p: p.name)
def test_reference_fixed_streams_load(path: Path) -> None:
    load_config(path, FixedStreamConfig)


@pytest.mark.parametrize("path", references("components/model"), ids=lambda p: p.name)
def test_reference_scripted_streams_name_reference_fixed_streams(path: Path) -> None:
    for stream in load_config(path, ScriptedStreamConfig).streams:
        if isinstance(stream, str):
            load_config(CONFIGS / "components" / "fixed-stream" / f"{stream}.yaml", FixedStreamConfig)


@pytest.mark.parametrize("path", references("commands/play"), ids=lambda p: p.name)
def test_reference_plays_name_reference_scripted_streams(path: Path) -> None:
    model = load_config(path, PlayConfig).model
    assert isinstance(model, str)
    load_config(CONFIGS / "components" / "model" / f"{model}.yaml", ScriptedStreamConfig)

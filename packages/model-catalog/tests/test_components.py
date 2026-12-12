"""The catalog's factories as components: the tracked reference configs, built and acted on."""

import io
import json
import shutil
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest

import otter_model_stream.service as model_stream
from otter_core.components import BuildContext, build, check, load_component
from otter_core.config import ConfigError
from otter_core.paths import COMPONENTS_DIR
from otter_core.runner import run_component
from otter_model_catalog.cli import PACKAGE
from otter_model_stream.config import StreamConfig
from otter_model_stream.events import Finish, StreamEvent, TextDelta

REFERENCE_COMPONENTS = sorted((Path(__file__).parents[1] / "configs" / COMPONENTS_DIR).rglob("*.yaml"))


@pytest.fixture
def root(references: Path, data_dir: Path) -> Path:
    shutil.copytree(data_dir, references / "data" / PACKAGE)
    return references


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[StreamConfig]:
    """Replace model-stream's streaming with one that keeps each config and says Hello."""
    configs: list[StreamConfig] = []

    async def fake_stream(config: StreamConfig, *, client: object = None) -> AsyncGenerator[StreamEvent]:
        configs.append(config)
        yield TextDelta(text="Hello")
        yield Finish(reason="stop", provider_reason="stop")

    monkeypatch.setattr(model_stream, "stream", fake_stream)
    return configs


async def run(root: Path, component: str, actions: list[str]) -> tuple[list[dict[str, object]], str]:
    out = io.StringIO()
    await run_component(component, actions, root=root, runs=root / "runs", argv=[], as_json=False, out=out, err=io.StringIO())
    (path,) = (root / "runs").glob("*.jsonl")
    return [json.loads(line) for line in path.read_text().splitlines()], out.getvalue()


@pytest.mark.parametrize("path", REFERENCE_COMPONENTS, ids=lambda path: f"{path.parent.name}/{path.name}")
async def test_reference_components_build(root: Path, path: Path) -> None:
    built = await build(check(load_component(path, components_dir=root / COMPONENTS_DIR)), BuildContext(root=root))
    assert built is not None


async def test_a_catalog_model_streams_with_layered_settings(root: Path, sent: list[StreamConfig]) -> None:
    lines, out = await run(root, "model-catalog:model:zai-anthropic", ["model-stream:hello"])

    (config,) = sent
    assert config.model.protocol == "anthropic-messages"
    assert config.model.request["max_tokens"] == 2048  # the override, over the catalog's 8192
    assert config.model.caching is not None and config.model.caching.conversation == "1h"
    assert '"text": "Hello"' in out
    catalog = lines[1]["config"]["catalog"]  # type: ignore[index]
    assert catalog["!component"]["config"]["providers"]["zai-coding-plan"]  # the catalog in full


async def test_resolving_on_a_catalog_shows_how_a_model_would_be_built(root: Path, sent: list[StreamConfig]) -> None:
    lines, _ = await run(root, "model-catalog:catalog:example", ["model-catalog:resolve-glm"])

    result = next(line for line in lines if line["kind"] == "result")["value"]
    assert isinstance(result, dict)
    assert (result["protocol"], result["protocol_reason"]) == ("chat-completions", "models.dev")
    assert result["thinking"]["applied"] == "effort: high"
    assert result["client"]["api_key"] == "${ZAI_CODING_API_KEY}"
    assert sent == []  # nothing streamed


async def test_a_model_needs_a_snapshot(references: Path) -> None:
    with pytest.raises(Exception, match="no models.dev snapshot"):
        await run(references, "model-catalog:model:zai-chat", ["model-stream:hello"])


def test_the_catalog_must_be_a_component(tmp_path: Path) -> None:
    path = tmp_path / "m.yaml"
    path.write_text("component: model-catalog:model\nconfig: {provider: p, model: m, catalog: example}\n")
    with pytest.raises(ConfigError, match="expected a component"):
        check(load_component(path, components_dir=tmp_path))

import json
from contextlib import aclosing
from pathlib import Path
from typing import Any

import httpx2
import pytest

from otter_core.components import BuildContext, build, check, load_component
from otter_core.config import ConfigError
from otter_core.paths import COMPONENTS_DIR
from otter_model_stream.config import ModelConfig, Tool, UserMessage
from otter_model_stream.events import Finish, TextDelta
from otter_model_stream.service import ModelStreamError, build_model
from otter_model_stream.service import model as model_factory

CONFIGS = Path(__file__).parents[1] / "configs" / "components" / "model"
FIXTURE = Path(__file__).parent / "fixtures" / "zai_tool_use.sse"
CLIENT = {"base_url": "https://llm.test", "api_key": "${MODEL_STREAM_TEST_KEY}"}
ANTHROPIC = {"protocol": "anthropic-messages", "client": CLIENT, "request": {"model": "m", "max_tokens": 4000}}


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.name)
async def test_reference_models_build(path: Path, references: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZAI_CODING_API_KEY", "test-key")
    plan = check(load_component(path, components_dir=references / COMPONENTS_DIR))
    assert callable(await build(plan, BuildContext(root=references)))


def test_a_model_holds_no_conversation(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"component": "model-stream:model", "config": {**ANTHROPIC, "messages": []}}), encoding="utf-8")
    with pytest.raises(ConfigError, match="messages"):
        check(load_component(path, components_dir=tmp_path))


def test_the_factory_checks_the_settings_when_it_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UNSET_MODEL_KEY", raising=False)
    with pytest.raises(ModelStreamError, match="UNSET_MODEL_KEY is not set"):
        model_factory(**{**ANTHROPIC, "client": {**CLIENT, "api_key": "${UNSET_MODEL_KEY}"}})  # type: ignore[arg-type]
    with pytest.raises(ModelStreamError, match="caching applies to anthropic-messages only"):
        model_factory(**{**ANTHROPIC, "protocol": "chat-completions", "caching": {"system": "1h"}})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"request": {"model": "m"}}, "max_tokens"),
        ({"request": {"model": "m", "max_tokens": 10, "system": "x"}}, "request sets system"),
        ({"client": {**CLIENT, "api_key": "${UNSET_MODEL_KEY}"}}, "UNSET_MODEL_KEY is not set"),
    ],
)
def test_building_checks_the_settings(fields: dict[str, Any], message: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UNSET_MODEL_KEY", raising=False)
    with pytest.raises(ModelStreamError, match=message):
        build_model(ModelConfig.model_validate({**ANTHROPIC, **fields}))


def test_caching_needs_anthropic_messages() -> None:
    with pytest.raises(ValueError, match="caching applies to anthropic-messages only"):
        ModelConfig.model_validate({**ANTHROPIC, "protocol": "chat-completions", "caching": {"system": "1h"}})


def test_a_bad_conversation_is_a_model_stream_error() -> None:
    model = build_model(ModelConfig.model_validate(ANTHROPIC))
    with pytest.raises(ModelStreamError, match="give a system_message, messages, or both"):
        model.stream_config(system_message=None, messages=[])


async def test_a_model_streams_any_conversation() -> None:
    from anthropic import AsyncAnthropic

    bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=FIXTURE.read_bytes())

    client = AsyncAnthropic(base_url="https://llm.test", api_key="k", max_retries=0,
                            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    model = build_model(ModelConfig.model_validate({**ANTHROPIC, "caching": {"system": "1h"}}), client=client)
    weather = Tool(name="get_weather", parameters={"type": "object"})

    for question in ("first?", "second?"):
        async with aclosing(
            model.stream(system_message="Be brief.", messages=[UserMessage(role="user", content=question)], tools=[weather])
        ) as events:
            received = [event async for event in events]
        assert isinstance(received[-1], Finish) and received[-1].reason == "tool_calls"

    assert [body["messages"][0]["content"] for body in bodies] == ["first?", "second?"]
    assert all(body["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"} for body in bodies)
    assert all(body["model"] == "m" and body["tools"][0]["name"] == "get_weather" for body in bodies)
    assert not any(isinstance(event, TextDelta) for event in received)

import json
from collections.abc import Callable
from contextlib import aclosing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI

from otter_chat_completions.config import AssistantMessage, Tool, ToolMessage, UserMessage
from otter_chat_completions.events import Finish, TextDelta
from otter_chat_completions_catalog.config import ProvidersConfig, StreamOverrides
from otter_chat_completions_catalog.service import (
    META_FILE,
    SNAPSHOT_FILE,
    SOURCE_URL,
    Catalog,
    CatalogError,
    load_catalog,
    update,
)

HI = [UserMessage(role="user", content="hi")]
WEATHER = Tool.model_validate({"function": {"name": "get_weather", "parameters": {"type": "object"}}})


def catalog(data_dir: Path, **providers: Any) -> Catalog:
    local = ProvidersConfig.model_validate({"providers": providers}) if providers else None
    return load_catalog(data_dir, local)


# --- loading -------------------------------------------------------------------------------


def test_missing_snapshot_says_to_update(tmp_path: Path) -> None:
    with pytest.raises(CatalogError, match="run `otter chat-completions-catalog update` first"):
        load_catalog(tmp_path / "nothing")


def test_catalog_reads_snapshot_and_builtins(data_dir: Path) -> None:
    loaded = catalog(data_dir)
    assert "zai-coding-plan" in loaded.providers
    assert loaded.age() < timedelta(minutes=1)
    assert loaded.model_info("zai-coding-plan", "glm-5.4").tool_call


def test_models_filters(data_dir: Path) -> None:
    loaded = catalog(data_dir)
    ids = [f"{p}/{m.id}" for p, m in loaded.models(providers=["zai-coding-plan"])]
    assert ids == ["zai-coding-plan/glm-5.3", "zai-coding-plan/glm-5.3-flash", "zai-coding-plan/glm-5.4"]
    with_deprecated = loaded.models(providers=["zai-coding-plan"], include_deprecated=True)
    assert len(with_deprecated) == 8
    assert [m.id for _, m in loaded.models(search="grok")] == ["x-ai/grok-4.3"]
    assert [m.id for _, m in loaded.models(providers=["zai"], reasoning=True)] == ["glm-4.7", "glm-5.2"]


@pytest.mark.parametrize(
    ("provider", "model", "message"),
    [
        ("zai-coding", "glm-5.4", "no provider 'zai-coding'; did you mean zai-coding-plan"),
        ("zai-coding-plan", "glm-5.5", "no model 'glm-5.5' for zai-coding-plan; did you mean glm-5.4"),
        ("zai", "glm-5.2", "provider 'zai' is not configured \\(configured: zai-coding-plan\\)"),
    ],
)
def test_unknown_or_unconfigured_names(data_dir: Path, provider: str, model: str, message: str) -> None:
    with pytest.raises(CatalogError, match=message):
        catalog(data_dir).streamer(provider, model)


# --- building ------------------------------------------------------------------------------


def test_streamer_layers_its_settings(data_dir: Path) -> None:
    streamer = catalog(data_dir).streamer(
        "zai-coding-plan",
        "glm-5.4",
        thinking="medium",
        overrides=StreamOverrides(client={"timeout": 30}, request={"temperature": 0.2, "extra_body": {"x": 1}}),
    )
    resolution = streamer.resolution
    assert resolution.client == {
        "base_url": "https://api.z.ai/api/coding/paas/v4",
        "api_key": "${ZAI_CODING_API_KEY}",
        "timeout": 30,
        "max_retries": 2,
    }
    assert resolution.request == {
        "model": "glm-5.4",
        "max_tokens": 4096,
        "stream_options": {"include_usage": True},
        "extra_body": {"tool_stream": True, "x": 1},
        "reasoning_effort": "high",
        "temperature": 0.2,
    }
    assert resolution.thinking is not None and resolution.thinking.applied == "reasoning_effort: high"


def test_config_for_a_call(data_dir: Path) -> None:
    streamer = catalog(data_dir).streamer("zai-coding-plan", "glm-5.4")
    history: list[UserMessage | AssistantMessage | ToolMessage] = [
        UserMessage(role="user", content="weather?"),
        AssistantMessage.model_validate(
            {"role": "assistant", "reasoning_content": "check", "tool_calls": [
                {"id": "c1", "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}]}
        ),
        ToolMessage(role="tool", tool_call_id="c1", content="rain"),
    ]
    config = streamer.config(messages=history, tools=[WEATHER], system_message="Be brief.")

    assert config.client.api_key.get_secret_value() == "sk-test"
    roles = [message.role for message in config.request.messages]
    assert roles == ["system", "user", "assistant", "tool"]
    assert config.request.tools is not None and config.request.tools[0].function.name == "get_weather"
    assistant = config.request.messages[2]
    assert isinstance(assistant, AssistantMessage) and assistant.reasoning_content == "check"


def test_system_role_comes_from_the_provider(data_dir: Path) -> None:
    streamer = catalog(data_dir, **{"zai-coding-plan": {"system_role": "developer"}}).streamer(
        "zai-coding-plan", "glm-5.4"
    )
    config = streamer.config(messages=HI, system_message="Be brief.")
    assert config.request.messages[0].role == "developer"


def test_local_changes_merge_into_builtins(data_dir: Path) -> None:
    loaded = catalog(data_dir, **{"zai-coding-plan": {"request": {"max_tokens": 100, "extra_body": {"y": 2}}}})
    request = loaded.streamer("zai-coding-plan", "glm-5.4").resolution.request
    assert request["max_tokens"] == 100
    assert request["extra_body"] == {"tool_stream": True, "y": 2}
    assert request["stream_options"] == {"include_usage": True}  # untouched built-in setting


def test_local_file_can_add_a_provider(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZAI_API_KEY", "sk-zai")
    loaded = catalog(data_dir, zai={"api_key": "${ZAI_API_KEY}", "thinking": {"toggle": {
        "enable": {"thinking": {"type": "enabled"}}, "disable": {"thinking": {"type": "disabled"}}}}})
    resolution = loaded.streamer("zai", "glm-4.7", thinking="none").resolution
    assert resolution.client["base_url"] == "https://api.z.ai/api/paas/v4"
    assert resolution.request["extra_body"] == {"thinking": {"type": "disabled"}}


def test_new_local_provider_needs_full_settings(data_dir: Path) -> None:
    with pytest.raises(CatalogError, match="not a built-in provider, so give its full settings"):
        catalog(data_dir, zai={"system_role": "developer"})


def test_model_level_protocol_is_respected(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZENMUX_KEY", "sk-z")
    loaded = catalog(data_dir, zenmux={"api_key": "${ZENMUX_KEY}"})
    with pytest.raises(CatalogError, match="zenmux/minimax/minimax-m2.5 uses @ai-sdk/anthropic"):
        loaded.streamer("zenmux", "minimax/minimax-m2.5")
    assert loaded.streamer("zenmux", "openai/gpt-5.1").resolution.client["base_url"] == "https://zenmux.ai/api/v1"


def test_provider_without_openai_compatible_api_is_refused(data_dir: Path) -> None:
    loaded = catalog(data_dir, anthropic={"api_key": "${ZAI_CODING_API_KEY}"})
    with pytest.raises(CatalogError, match="uses @ai-sdk/anthropic, not an OpenAI-compatible API"):
        loaded.streamer("anthropic", "claude-opus-5-5")


def test_unset_key_fails_when_building(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ZAI_CODING_API_KEY")
    loaded = catalog(data_dir)  # loading needs no key
    with pytest.raises(CatalogError, match="ZAI_CODING_API_KEY is not set"):
        loaded.streamer("zai-coding-plan", "glm-5.4")


def test_invalid_override_fails_when_building(data_dir: Path) -> None:
    with pytest.raises(CatalogError, match="temperature"):
        catalog(data_dir).streamer("zai-coding-plan", "glm-5.4", overrides=StreamOverrides(request={"temperature": 9}))


def test_tools_need_a_tool_capable_model(data_dir: Path, models_dev: dict[str, Any]) -> None:
    models_dev["zai-coding-plan"]["models"]["glm-5.4"]["tool_call"] = False
    (data_dir / SNAPSHOT_FILE).write_text(json.dumps(models_dev), encoding="utf-8")
    streamer = catalog(data_dir).streamer("zai-coding-plan", "glm-5.4")
    with pytest.raises(CatalogError, match="does not support tool calls"):
        streamer.config(messages=HI, tools=[WEATHER])
    streamer.config(messages=HI)  # fine without tools


def test_system_messages_are_refused_in_messages(data_dir: Path) -> None:
    from otter_chat_completions.config import SystemMessage

    streamer = catalog(data_dir).streamer("zai-coding-plan", "glm-5.4")
    with pytest.raises(CatalogError, match="pass instructions as system_message"):
        streamer.config(messages=[SystemMessage(role="system", content="x")])  # type: ignore[list-item]


async def test_calling_the_streamer_streams(data_dir: Path) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "glm-5.4",
                 "choices": [{"index": 0, "delta": {"content": "Hi!"}, "finish_reason": "stop"}]}
        body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    client = AsyncOpenAI(base_url="https://llm.test/v1", api_key="k", max_retries=0,
                         http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    streamer = catalog(data_dir).streamer("zai-coding-plan", "glm-5.4", thinking="low")
    async with aclosing(streamer(messages=HI, system_message="Be brief.", client=client)) as events:
        received = [event async for event in events]

    assert TextDelta(text="Hi!") in received
    assert isinstance(received[-1], Finish)
    assert bodies[0]["reasoning_effort"] == "low"
    assert bodies[0]["tool_stream"] is True
    assert bodies[0]["messages"] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]


# --- updating ------------------------------------------------------------------------------

Handler = Callable[[httpx2.Request], httpx2.Response]


def http(handler: Handler) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


def catalog_json(**statuses: str | None) -> bytes:
    """A tiny models.dev document: provider p with the given models and statuses."""
    models = {name: {"id": name, **({"status": status} if status else {})} for name, status in statuses.items()}
    return json.dumps({"p": {"id": "p", "npm": "@ai-sdk/openai-compatible", "models": models}}).encode()


async def test_first_update_downloads(tmp_path: Path) -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, content=catalog_json(a=None, b=None), headers={"etag": '"v1"'})

    now = datetime(2026, 12, 1, tzinfo=UTC)
    summary = await update(tmp_path / "data", http=http(handler), now=now)

    assert str(requests[0].url) == SOURCE_URL
    assert "if-none-match" not in requests[0].headers
    assert (summary.modified, summary.providers, summary.models, summary.added) == (True, 1, 2, [])
    meta = json.loads((tmp_path / "data" / META_FILE).read_text())
    assert (meta["etag"], meta["fetched_at"]) == ('"v1"', "2026-12-01T00:00:00Z")


async def test_unchanged_update_only_records_the_check(tmp_path: Path) -> None:
    data = tmp_path / "data"
    await update(data, http=http(lambda _: httpx2.Response(200, content=catalog_json(a=None), headers={"etag": '"v1"'})),
                 now=datetime(2026, 12, 1, tzinfo=UTC))
    seen: list[str | None] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.headers.get("if-none-match"))
        return httpx2.Response(304)

    later = datetime(2026, 12, 9, tzinfo=UTC)
    summary = await update(data, http=http(handler), now=later)

    assert seen == ['"v1"']
    assert (summary.modified, summary.models) == (False, 1)
    assert summary.fetched_at == datetime(2026, 12, 1, tzinfo=UTC)
    assert json.loads((data / META_FILE).read_text())["checked_at"] == "2026-12-09T00:00:00Z"


async def test_changed_update_reports_differences(tmp_path: Path) -> None:
    data = tmp_path / "data"
    await update(data, http=http(lambda _: httpx2.Response(200, content=catalog_json(a=None, b=None, c=None))))
    newer = catalog_json(a=None, b="deprecated", d=None)
    summary = await update(data, http=http(lambda _: httpx2.Response(200, content=newer)))

    assert (summary.added, summary.removed, summary.deprecated) == (["p/d"], ["p/c"], ["p/b"])
    assert (data / SNAPSHOT_FILE).read_bytes() == newer


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx2.Response(503), "HTTP 503"),
        (httpx2.Response(200, content=b"<html>"), "not JSON"),
        (httpx2.Response(200, content=b"[1, 2]"), "not a models.dev provider catalog"),
    ],
)
async def test_bad_responses_keep_the_old_snapshot(tmp_path: Path, response: httpx2.Response, message: str) -> None:
    data = tmp_path / "data"
    await update(data, http=http(lambda _: httpx2.Response(200, content=catalog_json(a=None))))
    with pytest.raises(CatalogError, match=message):
        await update(data, http=http(lambda _: response))
    assert (data / SNAPSHOT_FILE).read_bytes() == catalog_json(a=None)


async def test_network_failure_is_a_catalog_error(tmp_path: Path) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no route", request=request)

    with pytest.raises(CatalogError, match="cannot fetch https://models.dev/api.json"):
        await update(tmp_path / "data", http=http(handler))

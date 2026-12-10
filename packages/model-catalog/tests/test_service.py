import json
from collections.abc import Callable
from contextlib import aclosing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
import pytest
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from otter_model_catalog.config import CatalogFile, StreamOverrides
from otter_model_catalog.service import (
    META_FILE,
    SNAPSHOT_FILE,
    SOURCE_URL,
    Catalog,
    CatalogError,
    load_catalog,
    update,
)
from otter_model_stream.config import AssistantMessage, Tool, ToolMessage, UserMessage
from otter_model_stream.events import Finish, TextDelta
from otter_model_stream.service import prepare

HI = [UserMessage(role="user", content="hi")]
WEATHER = Tool(name="get_weather", parameters={"type": "object"})
ZAI = "zai-coding-plan"


def catalog(data_dir: Path, *, models: dict[str, Any] | None = None, **providers: Any) -> Catalog:
    local = CatalogFile.model_validate({"providers": providers, "models": models or {}})
    return load_catalog(data_dir, local)


def sse_response(body: bytes) -> httpx2.Response:
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)


# --- loading -------------------------------------------------------------------------------


def test_missing_snapshot_says_to_update(tmp_path: Path) -> None:
    with pytest.raises(CatalogError, match="run `otter model-catalog update` first"):
        load_catalog(tmp_path / "nothing")


def test_catalog_reads_snapshot_and_builtins(data_dir: Path) -> None:
    loaded = catalog(data_dir)
    assert ZAI in loaded.providers
    assert loaded.age() < timedelta(minutes=1)
    assert loaded.model_info(ZAI, "glm-5.4").tool_call
    assert loaded.model_source(ZAI, "glm-5.4") == "models.dev"


def test_models_filters(data_dir: Path) -> None:
    loaded = catalog(data_dir)
    ids = [f"{p}/{m.id}" for p, m in loaded.models(providers=[ZAI])]
    assert ids == ["zai-coding-plan/glm-5.3", "zai-coding-plan/glm-5.3-flash", "zai-coding-plan/glm-5.4"]
    assert len(loaded.models(providers=[ZAI], include_deprecated=True)) == 8
    assert [m.id for _, m in loaded.models(search="grok")] == ["x-ai/grok-4.3"]
    assert [m.id for _, m in loaded.models(providers=["zai"], reasoning=True)] == ["glm-4.7", "glm-5.2"]


@pytest.mark.parametrize(
    ("provider", "model", "message"),
    [
        ("zai-coding", "glm-5.4", "no provider 'zai-coding' in models.dev or the local catalog; did you mean zai-coding-plan"),
        (ZAI, "glm-5.5", "no model 'glm-5.5' for zai-coding-plan in models.dev or the local catalog; did you mean glm-5.4"),
        ("zai", "glm-5.2", "provider 'zai' is not configured \\(configured: zai-coding-plan\\)"),
    ],
)
def test_unknown_or_unconfigured_names(data_dir: Path, provider: str, model: str, message: str) -> None:
    with pytest.raises(CatalogError, match=message):
        catalog(data_dir).streamer(provider, model)


# --- choosing the protocol -----------------------------------------------------------------


def test_protocol_defaults_to_models_dev(data_dir: Path) -> None:
    resolution = catalog(data_dir).streamer(ZAI, "glm-5.4").resolution
    assert (resolution.protocol, resolution.protocol_reason) == ("chat-completions", "models.dev")


def test_protocol_can_be_asked_for(data_dir: Path) -> None:
    resolution = catalog(data_dir).streamer(ZAI, "glm-5.4", protocol="anthropic-messages").resolution
    assert (resolution.protocol, resolution.protocol_reason) == ("anthropic-messages", "asked for")
    assert resolution.client["base_url"] == "https://api.z.ai/api/anthropic"
    assert resolution.caching is not None and resolution.caching.system == "1h"


def test_unconfigured_protocol_is_refused(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZAI_API_KEY", "sk-zai")
    loaded = catalog(data_dir, zai={"api_key": "${ZAI_API_KEY}", "protocols": {"chat-completions": {}}})
    with pytest.raises(CatalogError, match="zai has no settings for anthropic-messages \\(configured: chat-completions\\)"):
        loaded.streamer("zai", "glm-4.7", protocol="anthropic-messages")


def test_the_only_configured_protocol_is_used(data_dir: Path) -> None:
    """models.dev gives zenmux's minimax model the Anthropic protocol; only chat completions is set up."""
    loaded = catalog(data_dir, zenmux={"api_key": "${ZAI_CODING_API_KEY}", "protocols": {"chat-completions": {}}})
    resolution = loaded.streamer("zenmux", "minimax/minimax-m2.5").resolution
    assert resolution.protocol == "chat-completions"
    assert resolution.protocol_reason == "the only protocol configured for zenmux"
    assert resolution.client["base_url"] == "https://zenmux.ai/api/v1"  # the provider's, not the model's


def test_a_models_own_protocol_and_url_are_used(data_dir: Path) -> None:
    loaded = catalog(data_dir, zenmux={"api_key": "${ZAI_CODING_API_KEY}", "protocols": {
        "chat-completions": {}, "anthropic-messages": {"request": {"max_tokens": 1000}}}})
    resolution = loaded.streamer("zenmux", "minimax/minimax-m2.5").resolution
    assert (resolution.protocol, resolution.protocol_reason) == ("anthropic-messages", "models.dev")
    assert resolution.client["base_url"] == "https://zenmux.ai/api/anthropic"  # the SDK adds /v1 itself
    assert loaded.streamer("zenmux", "x-ai/grok-4.3").resolution.protocol == "chat-completions"


def test_anthropic_uses_its_own_api_when_models_dev_gives_none(data_dir: Path) -> None:
    loaded = catalog(data_dir, anthropic={"api_key": "${ZAI_CODING_API_KEY}", "protocols": {
        "anthropic-messages": {"request": {"max_tokens": 1000}}}})
    assert loaded.streamer("anthropic", "claude-opus-5-5").resolution.client["base_url"] == "https://api.anthropic.com"


def test_ambiguous_protocol_must_be_chosen(data_dir: Path, models_dev: dict[str, Any]) -> None:
    models_dev["zai"]["npm"] = "some-other-ai-sdk-provider"
    (data_dir / SNAPSHOT_FILE).write_text(json.dumps(models_dev), encoding="utf-8")
    loaded = catalog(data_dir, zai={"api_key": "${ZAI_CODING_API_KEY}", "protocols": {
        "chat-completions": {"base_url": "https://llm.test/v1"},
        "anthropic-messages": {"base_url": "https://llm.test", "request": {"max_tokens": 1000}}}})
    with pytest.raises(CatalogError, match="models.dev gives no protocol we support; choose a protocol"):
        loaded.streamer("zai", "glm-4.7")
    assert loaded.streamer("zai", "glm-4.7", protocol="anthropic-messages").resolution.protocol == "anthropic-messages"


def test_a_protocol_without_a_url_needs_a_base_url(data_dir: Path) -> None:
    loaded = catalog(data_dir, zai={"api_key": "${ZAI_CODING_API_KEY}", "protocols": {"anthropic-messages": {}}})
    with pytest.raises(CatalogError, match="models.dev gives no anthropic-messages URL for zai; set protocols"):
        loaded.streamer("zai", "glm-4.7")


# --- building ------------------------------------------------------------------------------


def test_streamer_layers_its_settings(data_dir: Path) -> None:
    streamer = catalog(data_dir).streamer(
        ZAI,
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
    assert resolution.thinking is not None and resolution.thinking.applied == "effort: high"
    assert resolution.caching is None


def test_protocol_thinking_options_add_to_models_dev(data_dir: Path) -> None:
    """Z.ai's Anthropic endpoint can turn thinking off, which models.dev doesn't list for glm-5.4."""
    loaded = catalog(data_dir)
    off = loaded.streamer(ZAI, "glm-5.4", protocol="anthropic-messages", thinking="none").resolution
    assert off.request["thinking"] == {"type": "disabled"}
    on = loaded.streamer(ZAI, "glm-5.4", protocol="anthropic-messages", thinking="high").resolution
    assert on.request["thinking"] == {"type": "enabled", "budget_tokens": 4095}  # kept below max_tokens 4096
    chat = loaded.streamer(ZAI, "glm-5.4", thinking="none").resolution
    assert chat.request["reasoning_effort"] == "low"  # chat completions can't turn it off


def test_caching_override(data_dir: Path) -> None:
    from otter_model_stream.config import Caching

    loaded = catalog(data_dir)
    overrides = StreamOverrides(caching=Caching(system="5m"))
    resolution = loaded.streamer(ZAI, "glm-5.4", protocol="anthropic-messages", overrides=overrides).resolution
    assert resolution.caching == Caching(system="5m")
    with pytest.raises(CatalogError, match="caching applies to anthropic-messages only"):
        loaded.streamer(ZAI, "glm-5.4", overrides=overrides)


def test_config_for_a_call(data_dir: Path) -> None:
    streamer = catalog(data_dir).streamer(ZAI, "glm-5.4", protocol="anthropic-messages")
    history: list[UserMessage | AssistantMessage | ToolMessage] = [
        UserMessage(role="user", content="weather?"),
        AssistantMessage.model_validate({"role": "assistant", "content": [
            {"type": "tool_call", "id": "c1", "name": "get_weather", "arguments": {"city": "Paris"}}]}),
        ToolMessage(role="tool", tool_call_id="c1", content="rain"),
    ]
    config = streamer.config(messages=history, tools=[WEATHER], system_message="Be brief.")
    assert config.protocol == "anthropic-messages"
    prepared = prepare(config)
    assert prepared.client.api_key.get_secret_value() == "sk-test"
    sent = prepared.request.model_dump(mode="json", exclude_none=True)
    assert [m["role"] for m in sent["messages"]] == ["user", "assistant", "user"]
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_local_changes_merge_into_builtins(data_dir: Path) -> None:
    loaded = catalog(data_dir, **{ZAI: {"protocols": {"chat-completions": {
        "request": {"max_tokens": 100, "extra_body": {"y": 2}}}}}})
    request = loaded.streamer(ZAI, "glm-5.4").resolution.request
    assert request["max_tokens"] == 100
    assert request["extra_body"] == {"tool_stream": True, "y": 2}
    assert request["stream_options"] == {"include_usage": True}  # untouched built-in setting
    assert loaded.providers[ZAI].protocols["anthropic-messages"].caching is not None  # other protocol untouched


def test_local_file_can_add_a_provider(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZAI_API_KEY", "sk-zai")
    loaded = catalog(data_dir, zai={"api_key": "${ZAI_API_KEY}", "protocols": {"chat-completions": {"thinking": {
        "toggle": {"enable": {"extra_body": {"thinking": {"type": "enabled"}}},
                   "disable": {"extra_body": {"thinking": {"type": "disabled"}}}}}}}})
    resolution = loaded.streamer("zai", "glm-4.7", thinking="none").resolution
    assert resolution.client["base_url"] == "https://api.z.ai/api/paas/v4"
    assert resolution.request["extra_body"] == {"thinking": {"type": "disabled"}}


def test_new_local_provider_needs_full_settings(data_dir: Path) -> None:
    with pytest.raises(CatalogError, match="not a built-in provider, so give its full settings"):
        catalog(data_dir, zai={"protocols": {"chat-completions": {}}})


def test_local_file_can_add_and_correct_models(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_KEY", "unused")
    loaded = catalog(
        data_dir,
        models={
            "my-ollama": {"qwen3": {"reasoning": True, "reasoning_options": [{"type": "toggle"}], "tool_call": True}},
            ZAI: {"glm-5.4": {"tool_call": False}},
        },
        **{"my-ollama": {"api_key": "${OLLAMA_KEY}", "protocols": {"chat-completions": {
            "base_url": "http://localhost:11434/v1",
            "thinking": {"toggle": {"enable": {"extra_body": {"think": True}}, "disable": {"extra_body": {"think": False}}}},
        }}}},
    )
    assert loaded.model_source("my-ollama", "qwen3") == "local catalog"
    assert loaded.model_source(ZAI, "glm-5.4") == "models.dev + local catalog"
    assert not loaded.model_info(ZAI, "glm-5.4").tool_call
    assert loaded.model_info(ZAI, "glm-5.4").reasoning  # the rest of models.dev's data is kept
    resolution = loaded.streamer("my-ollama", "qwen3", thinking="high").resolution
    assert resolution.protocol_reason == "the only protocol configured for my-ollama"
    assert resolution.client["base_url"] == "http://localhost:11434/v1"
    assert resolution.request["extra_body"] == {"think": True}


def test_url_placeholders_need_a_base_url(data_dir: Path, models_dev: dict[str, Any]) -> None:
    models_dev["zai"]["api"] = "https://${RESOURCE}.example/v1"
    (data_dir / SNAPSHOT_FILE).write_text(json.dumps(models_dev), encoding="utf-8")
    loaded = catalog(data_dir, zai={"api_key": "${ZAI_CODING_API_KEY}", "protocols": {"chat-completions": {}}})
    with pytest.raises(CatalogError, match="has placeholders"):
        loaded.streamer("zai", "glm-4.7")


def test_unset_key_fails_when_building(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ZAI_CODING_API_KEY")
    loaded = catalog(data_dir)  # loading needs no key
    with pytest.raises(CatalogError, match="ZAI_CODING_API_KEY is not set"):
        loaded.streamer(ZAI, "glm-5.4")


def test_invalid_override_fails_when_building(data_dir: Path) -> None:
    with pytest.raises(CatalogError, match="temperature"):
        catalog(data_dir).streamer(ZAI, "glm-5.4", overrides=StreamOverrides(request={"temperature": 9}))


def test_tools_need_a_tool_capable_model(data_dir: Path) -> None:
    streamer = catalog(data_dir, models={ZAI: {"glm-5.4": {"tool_call": False}}}).streamer(ZAI, "glm-5.4")
    with pytest.raises(CatalogError, match="does not support tool calls"):
        streamer.config(messages=HI, tools=[WEATHER])
    streamer.config(messages=HI)  # fine without tools


async def test_calling_the_streamer_streams_chat_completions(data_dir: Path) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "glm-5.4",
                 "choices": [{"index": 0, "delta": {"content": "Hi!"}, "finish_reason": "stop"}]}
        return sse_response(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())

    client = AsyncOpenAI(base_url="https://llm.test/v1", api_key="k", max_retries=0,
                         http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    streamer = catalog(data_dir).streamer(ZAI, "glm-5.4", thinking="low")
    async with aclosing(streamer(messages=HI, system_message="Be brief.", client=client)) as events:
        received = [event async for event in events]

    assert TextDelta(text="Hi!") in received
    assert isinstance(received[-1], Finish) and received[-1].reason == "stop"
    assert bodies[0]["reasoning_effort"] == "low"
    assert bodies[0]["tool_stream"] is True
    assert bodies[0]["messages"] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]


async def test_calling_the_streamer_streams_anthropic_messages(data_dir: Path) -> None:
    bodies: list[dict[str, Any]] = []
    events_sse: list[dict[str, Any]] = [
        {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "glm-5.4",
         "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 3, "output_tokens": 0}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi!"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
         "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    ]

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return sse_response("".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events_sse).encode())

    client = AsyncAnthropic(base_url="https://llm.test", api_key="k", max_retries=0,
                            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    streamer = catalog(data_dir).streamer(ZAI, "glm-5.4", protocol="anthropic-messages", thinking="none")
    async with aclosing(streamer(messages=HI, system_message="Be brief.", client=client)) as events:
        received = [event async for event in events]

    assert TextDelta(text="Hi!") in received
    assert isinstance(received[-1], Finish) and received[-1].provider_reason == "end_turn"
    assert bodies[0]["thinking"] == {"type": "disabled"}
    assert bodies[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert bodies[0]["system"] == [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]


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

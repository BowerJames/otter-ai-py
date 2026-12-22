"""Reading and updating a copy of models.dev, from a small file of the same shape."""

import json
from pathlib import Path

import httpx2
import pytest
from pydantic import JsonValue

from otter_models_dev.config import SHIPPED
from otter_models_dev.service import ModelsDev, ModelsDevError, models_dev

URL = "https://models.dev/api.json"
WHOLE: dict[str, JsonValue] = {
    "openai": {
        "id": "openai",
        "models": {
            "new": {"id": "new", "tools": True, "cost": {"input": 0.1}, "options": [{"type": "effort", "on": True}]},
            "old": {"id": "old", "status": "deprecated"},
        },
    },
    "zai": {"id": "zai", "name": "Z.ai – GLM", "models": {"glm": {"id": "glm"}}},
    "other": {"id": "other", "models": {}},
}


@pytest.fixture
def source(tmp_path: Path) -> str:
    path = tmp_path / "api.json"
    path.write_text(json.dumps(WHOLE), encoding="utf-8")
    return str(path)


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    return tmp_path / "copy" / "models-dev.json"


@pytest.fixture
def models(source: str, copy: Path) -> ModelsDev:
    copy.parent.mkdir()
    return models_dev(path=copy, source=source)


# --- Updating ------------------------------------------------------------------------------


async def test_an_update_saves_what_the_query_keeps_unchanged(models: ModelsDev) -> None:
    await models.update("{openai, zai}")
    assert models.query(".") == {"openai": WHOLE["openai"], "zai": WHOLE["zai"]}


async def test_an_update_replaces_the_copy(models: ModelsDev, copy: Path) -> None:
    await models.update("{openai, zai}")
    await models.update("{zai}")
    assert models.query("keys") == ["zai"]
    assert list(copy.parent.iterdir()) == [copy], "no temporary file is left"


async def test_queries_merge_and_may_leave_out_models_and_fields(models: ModelsDev) -> None:
    await models.update(
        '({openai: (.openai | .models |= with_entries(select(.value.status != "deprecated")))}) * ({zai: {id: .zai.id}})'
    )
    assert models.query("keys") == ["openai", "zai"]
    assert models.query(".openai.models | keys") == ["new"]
    assert models.query(".zai") == {"id": "zai"}


@pytest.mark.parametrize(
    ("query", "message"),
    [
        (".openai.models", "models.dev has no new"),
        ("{opnai}", "models.dev has no opnai"),
        ("{openai: .zai}", "openai.id is not what models.dev has there"),
        (".openai.models.new.tools = 1", "openai.models.new.tools is not what models.dev has there"),
        (".openai.models.new.options[0].on = 1", "openai.models.new.options is not what models.dev has there"),
        (".openai.models.new.options = []", "openai.models.new.options is not what models.dev has there"),
        ("{}", "must give an object of providers by id, not {}"),
        (".openai.id", 'must give an object of providers by id, not "openai"'),
        ("{openai", "is not valid jq"),
        (".openai.id.nope", "failed: "),
        ("empty", "gave no result"),
        ("repeat({openai})", "gave more than one result"),
    ],
)
async def test_a_refused_update_leaves_the_copy_alone(models: ModelsDev, copy: Path, query: str, message: str) -> None:
    await models.update("{openai}")
    before = copy.read_bytes()
    with pytest.raises(ModelsDevError) as caught:
        await models.update(query)
    assert message in str(caught.value)
    assert copy.read_bytes() == before


async def test_an_update_downloads_a_url(copy: Path) -> None:
    copy.parent.mkdir()
    seen: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, json=WHOLE)

    models = ModelsDev(copy, URL, transport=httpx2.MockTransport(respond))
    await models.update("{zai}")
    assert models.query(".zai.name") == "Z.ai – GLM"
    assert [str(request.url) for request in seen] == [URL]


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx2.Response(503), f"{URL}: HTTP 503"),
        (httpx2.Response(200, text="<html>"), f"{URL} is not JSON"),
        (httpx2.Response(200, json=[1]), "expected an object of providers by id"),
    ],
)
async def test_a_bad_download_is_reported(copy: Path, response: httpx2.Response, message: str) -> None:
    models = ModelsDev(copy, URL, transport=httpx2.MockTransport(lambda _: response))
    with pytest.raises(ModelsDevError, match=message):
        await models.update("{openai}")
    assert not copy.exists()


async def test_an_unreachable_source_is_reported(copy: Path) -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no route", request=request)

    with pytest.raises(ModelsDevError, match="cannot reach https://models.dev/api.json: no route"):
        await ModelsDev(copy, URL, transport=httpx2.MockTransport(refuse)).update("{openai}")


async def test_files_that_cannot_be_read_or_written_are_reported(tmp_path: Path, source: str) -> None:
    with pytest.raises(ModelsDevError, match="cannot read"):
        await models_dev(path=tmp_path / "copy.json", source=str(tmp_path / "missing.json")).update("{openai}")
    with pytest.raises(ModelsDevError, match="cannot write"):
        await models_dev(path=tmp_path / "no-folder" / "copy.json", source=source).update("{openai}")


# --- Reading -------------------------------------------------------------------------------


async def test_a_query_for_something_missing_is_null(models: ModelsDev) -> None:
    await models.update("{openai}")
    assert models.query('.openai.models["typo"].limit') is None


@pytest.mark.parametrize(
    ("query", "message"),
    [
        (".openai.models[", "is not valid jq"),
        (".openai.models[]", "gave more than one result; collect them with"),
        ("empty", "gave no result"),
    ],
)
async def test_a_bad_query_is_reported(models: ModelsDev, query: str, message: str) -> None:
    await models.update("{openai}")
    with pytest.raises(ModelsDevError, match=message):
        models.query(query)


def test_reading_before_any_update_says_what_to_do(models: ModelsDev, copy: Path) -> None:
    with pytest.raises(ModelsDevError, match="run an update") as caught:
        models.query("keys")
    assert str(copy) in str(caught.value)


def test_relative_paths_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ModelsDevError, match="path must be absolute"):
        models_dev(path=Path("copy.json"))
    with pytest.raises(ModelsDevError, match="source must be an http"):
        models_dev(path=tmp_path / "copy.json", source="api.json")


# --- The shipped copy ----------------------------------------------------------------------


def test_the_shipped_copy_has_the_providers_we_use() -> None:
    assert SHIPPED.is_file()
    models = models_dev()
    assert models.query("keys") == ["openai", "zai-coding-plan"]
    assert models.query("map_values(.models | length > 0) | all") is True
    assert models.query("[to_entries[] | .key == .value.id] | all") is True

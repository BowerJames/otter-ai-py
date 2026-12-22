"""A saved copy of part of models.dev, in models.dev's own shape. CLI-free.

    models = models_dev()                                       # the copy shipped with the package
    models.query('.openai.models["gpt-6-luna"].limit')          # jq: what to read from it

    models = models_dev(path=Path("/somewhere/models-dev.json"))
    await models.update('{openai, "zai-coding-plan"}')          # jq: what to save from models.dev

As a component:

    factory: otter_models_dev:models_dev
    config: {}

The copy holds what models.dev says and nothing of ours: what to do with it, corrections included,
is for whoever reads it. An update may leave out anything, but what it keeps must be where
models.dev has it, unchanged, so a query means the same on the copy as on the whole of models.dev.

Reading never uses the network. The shipped copy is updated by scripts/update_models_dev.py, as a
change to commit: updating it while an application runs would change what the same code does.
"""

import json
import os
import tempfile
from itertools import islice
from pathlib import Path
from typing import Annotated, Any

import httpx2
import jq  # type: ignore[import-not-found]  # a compiled module without types
from pydantic import Field, JsonValue

from otter_core.errors import OtterError
from otter_models_dev.config import SHIPPED, SOURCE_URL

__all__ = ["ModelsDev", "ModelsDevError", "models_dev"]

TIMEOUT = 120.0
"""Seconds to wait on models.dev."""


class ModelsDevError(OtterError):
    """A query that isn't jq or doesn't give one result, an update that wouldn't save a part of
    models.dev, or a source or copy that can't be read."""


class ModelsDev:
    """A copy of part of models.dev at `path`. Built by models_dev; `transport` replaces the
    network in tests."""

    def __init__(self, path: Path, source: str, *, transport: httpx2.AsyncBaseTransport | None = None) -> None:
        if not path.is_absolute():
            raise ModelsDevError(f"path must be absolute, not {str(path)!r}")
        if not _is_url(source) and not Path(source).is_absolute():
            raise ModelsDevError(f"source must be an http(s) URL or an absolute path, not {source!r}")
        self._path = path
        self._source = source
        self._transport = transport

    def query(self, query: str) -> JsonValue:
        """The one result of the jq program `query` on the copy. As in jq, something that isn't
        there is null, not an error; collect several results into one with [...]."""
        program = _compile(query)
        try:
            text = self._path.read_bytes()
        except FileNotFoundError as exc:
            raise ModelsDevError(f"no models.dev data at {self._path}: run an update to save some") from exc
        except OSError as exc:
            raise ModelsDevError(f"cannot read {self._path}: {exc}") from exc
        return _run(program, query, _parse(text, str(self._path)))

    async def update(self, query: str) -> None:
        """Replace the copy with the result of the jq program `query` on the whole of models.dev,
        which must be a part of it: things left out, nothing moved, renamed or changed. The copy
        is left as it was if anything fails."""
        program = _compile(query)
        whole = _parse(await self._fetch(), self._source)
        part = _run(program, query, whole)
        if not isinstance(part, dict) or not part:
            raise ModelsDevError(f"{query!r} must give an object of providers by id, not {_shown(part)}")
        if problem := _not_a_part(part, whole):
            raise ModelsDevError(f"{query!r} doesn't give a part of models.dev: {problem}")
        self._write(json.dumps(part, indent=2, sort_keys=True, ensure_ascii=False) + "\n")

    async def _fetch(self) -> bytes:
        if not _is_url(self._source):
            try:
                return Path(self._source).read_bytes()
            except OSError as exc:
                raise ModelsDevError(f"cannot read {self._source}: {exc}") from exc
        try:
            async with httpx2.AsyncClient(
                transport=self._transport,
                timeout=TIMEOUT,
                follow_redirects=True,
                headers={"User-Agent": "otter-models-dev"},
            ) as client:
                response = await client.get(self._source)
        except httpx2.HTTPError as exc:
            raise ModelsDevError(f"cannot reach {self._source}: {str(exc) or type(exc).__name__}") from exc
        if not response.is_success:
            raise ModelsDevError(f"{self._source}: HTTP {response.status_code}")
        return response.content

    def _write(self, text: str) -> None:
        """Write beside the copy, then swap it in, so the copy is always whole."""
        try:
            descriptor, name = tempfile.mkstemp(dir=self._path.parent, prefix=f".{self._path.name}.")
            temporary = Path(name)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                    file.write(text)
                temporary.chmod(0o644)  # mkstemp's files are private to the user
                temporary.replace(self._path)
            finally:
                temporary.unlink(missing_ok=True)
        except OSError as exc:
            raise ModelsDevError(f"cannot write {self._path}: {exc}") from exc


def models_dev(
    path: Annotated[
        Path, Field(description="The copy's file, an absolute path. Omit for the one shipped with the package.")
    ] = SHIPPED,
    source: Annotated[
        str, Field(description="What update() reads: models.dev's api.json, as an http(s) URL or an absolute path.")
    ] = SOURCE_URL,
) -> ModelsDev:
    """A copy of part of models.dev, read with `query` and replaced with `update`, both taking jq."""
    return ModelsDev(path, source)


# --- Helpers -------------------------------------------------------------------------------


def _is_url(source: str) -> bool:
    return source.startswith(("https://", "http://"))


def _parse(text: bytes, where: str) -> dict[str, JsonValue]:
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ModelsDevError(f"{where} is not JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ModelsDevError(f"{where} is not models.dev data: expected an object of providers by id")
    return data


def _compile(query: str) -> Any:
    try:
        return jq.compile(query)
    except ValueError as exc:
        raise ModelsDevError(f"{query!r} is not valid jq: {exc}") from exc


def _run(program: Any, query: str, data: dict[str, JsonValue]) -> JsonValue:
    try:
        # Two are enough to know there is more than one: a jq program can go on for ever.
        results: list[JsonValue] = list(islice(program.input_value(data), 2))
    except ValueError as exc:
        raise ModelsDevError(f"{query!r} failed: {exc}") from exc
    if not results:
        raise ModelsDevError(f"{query!r} gave no result")
    if len(results) > 1:
        raise ModelsDevError(f"{query!r} gave more than one result; collect them with [...]")
    return results[0]


def _not_a_part(part: JsonValue, whole: JsonValue, at: str = "") -> str | None:
    """What stops `part` being `whole` with things left out, or None if it is. Objects may lack
    keys; anything else, lists included, must be the same."""
    if isinstance(part, dict) and isinstance(whole, dict):
        for key, value in part.items():
            path = f"{at}.{key}" if at else key
            if key not in whole:
                return f"models.dev has no {path}"
            if problem := _not_a_part(value, whole[key], path):
                return problem
        return None
    return None if _same(part, whole) else f"{at} is not what models.dev has there"


def _same(one: JsonValue, other: JsonValue) -> bool:
    """Whether two JSON values are equal; unlike Python's ==, true is not 1."""
    if isinstance(one, dict) and isinstance(other, dict):
        return one.keys() == other.keys() and all(_same(value, other[key]) for key, value in one.items())
    if isinstance(one, list) and isinstance(other, list):
        return len(one) == len(other) and all(map(_same, one, other))
    return isinstance(one, bool) == isinstance(other, bool) and one == other


def _shown(value: JsonValue) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= 60 else f"{text[:60]}..."

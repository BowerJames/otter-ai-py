"""JSON Schema snapshots of every package's interfaces: config and output models, and factories.

- Every pydantic model in the `__all__` of a module an `otter.schemas` entry point names gets a
  committed snapshot at `<module dir>/schemas/<Model>.schema.json`.
- Every factory gets one for the component files that use it, at
  `<module dir>/schemas/<factory>.component.schema.json` (point a component file at it with
  `# yaml-language-server: $schema=...` for editor hints).

So any interface change shows up as a diff.
"""

import json
import sys
from importlib.metadata import entry_points
from pathlib import Path
from types import ModuleType

from pydantic import BaseModel

from otter_core.components import component_schema, registered_factories
from otter_core.registry import SCHEMA_GROUP

SCHEMA_DIR_NAME = "schemas"
SCHEMA_SUFFIX = ".schema.json"
COMPONENT_SCHEMA_SUFFIX = ".component.schema.json"


def config_models(module: ModuleType) -> list[type[BaseModel]]:
    """The pydantic models a config module exports through `__all__`."""
    names: list[str] | None = getattr(module, "__all__", None)
    if names is None:
        raise TypeError(f"{module.__name__} must define __all__ listing its config models")
    models: list[type[BaseModel]] = []
    for name in names:
        obj = getattr(module, name)
        if isinstance(obj, type) and issubclass(obj, BaseModel):
            models.append(obj)
    return models


def render_schema(model: type[BaseModel]) -> str:
    """The snapshot text for `model`: stable key order, trailing newline."""
    return json.dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n"


def expected_schemas() -> dict[Path, str]:
    """Every snapshot path that should exist, mapped to the content it should have."""
    expected: dict[Path, str] = {}
    for ep in entry_points(group=SCHEMA_GROUP):
        module = ep.load()
        if not isinstance(module, ModuleType) or module.__file__ is None:
            raise TypeError(f"{SCHEMA_GROUP} entry point {ep.name!r} must name a module, got {ep.value!r}")
        directory = Path(module.__file__).parent / SCHEMA_DIR_NAME
        for model in config_models(module):
            expected[directory / f"{model.__name__}{SCHEMA_SUFFIX}"] = render_schema(model)
    for found in registered_factories().values():
        module_file = sys.modules[found.function.__module__].__file__
        assert module_file is not None
        name = found.id.partition(":")[2]
        expected[Path(module_file).parent / SCHEMA_DIR_NAME / f"{name}{COMPONENT_SCHEMA_SUFFIX}"] = (
            json.dumps(component_schema(found), indent=2, sort_keys=True) + "\n"
        )
    return expected


def _stale(expected: dict[Path, str]) -> list[Path]:
    stale = [
        path
        for path, content in expected.items()
        if not path.is_file() or path.read_text(encoding="utf-8") != content
    ]
    for directory in {path.parent for path in expected}:
        stale.extend(path for path in directory.glob(f"*{SCHEMA_SUFFIX}") if path not in expected)
    return sorted(stale)


def stale_schemas() -> list[Path]:
    """Snapshots that are missing, out of date, or left over from a removed model."""
    return _stale(expected_schemas())


def write_schemas() -> list[Path]:
    """Bring every snapshot in line with its model. Returns the paths written or removed."""
    expected = expected_schemas()
    stale = _stale(expected)
    for path in stale:
        if path in expected:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(expected[path], encoding="utf-8")
        else:
            path.unlink()
    return stale

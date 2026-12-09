import json
from types import ModuleType

import pytest
from pydantic import BaseModel

from otter_core.config import BaseConfig
from otter_core.schemas import config_models, render_schema


class Alpha(BaseConfig):
    """An alpha config."""

    value: int


class NotAModel:
    pass


def make_module(**attrs: object) -> ModuleType:
    module = ModuleType("fake_config")
    for name, value in attrs.items():
        setattr(module, name, value)
    return module


def test_config_models_takes_models_from_all() -> None:
    module = make_module(__all__=["Alpha", "NotAModel", "CONSTANT"], Alpha=Alpha, NotAModel=NotAModel, CONSTANT=1)
    assert config_models(module) == [Alpha]


def test_config_models_requires_all() -> None:
    with pytest.raises(TypeError, match="must define __all__"):
        config_models(make_module(Alpha=Alpha))


def test_render_schema_is_stable_json() -> None:
    rendered = render_schema(Alpha)
    assert rendered.endswith("}\n")
    schema = json.loads(rendered)
    assert schema["title"] == "Alpha"
    assert schema["description"] == "An alpha config."
    assert schema["additionalProperties"] is False
    assert rendered == render_schema(Alpha)


def test_render_schema_accepts_any_model() -> None:
    class Plain(BaseModel):
        x: str

    assert json.loads(render_schema(Plain))["required"] == ["x"]

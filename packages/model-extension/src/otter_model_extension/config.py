"""The package's input contract: what a switch names, as the `model` command takes it (`thinking`
changes its level) and as its `model_change` entry keeps it."""

from typing import Annotated

from otter_core.config import BaseConfig
from otter_model_catalog.interfaces import ThinkingLevel
from pydantic import Field

__all__ = ["MODEL_CHANGE", "ModelChange"]

MODEL_CHANGE = "model_change"
"""The type of the entry a switch is kept in; its data is a ModelChange."""


class ModelChange(BaseConfig):
    """A model, as the catalog builds it: the `model` command's arguments, and a `model_change`
    entry's data."""

    provider: Annotated[str, Field(min_length=1, description="Provider id, e.g. zai-coding-plan.")]
    model: Annotated[str, Field(min_length=1, description="Model id, e.g. glm-5.4.")]
    protocol: str = Field(description="The protocol, which the provider must speak.")
    thinking: ThinkingLevel = Field(description="The thinking level, which the provider maps to the nearest the model has.")

"""The package's input contract: what a switch names, as the `model` command takes it and as its
`model_change` entry keeps it."""

from typing import Annotated

from otter_core.config import BaseConfig
from otter_model_catalog.config import ThinkingLevel
from otter_model_stream.conversation import Protocol
from pydantic import Field

__all__ = ["MODEL_CHANGE", "ModelChange"]

MODEL_CHANGE = "model_change"
"""The type of the entry a switch is kept in; its data is a ModelChange."""


class ModelChange(BaseConfig):
    """A model, as the source builds it: the `model` command's arguments, and a `model_change`
    entry's data."""

    provider: Annotated[str, Field(min_length=1, description="Provider id, e.g. zai-coding-plan.")]
    model: Annotated[str, Field(min_length=1, description="Model id, e.g. glm-5.4.")]
    protocol: Protocol | None = Field(default=None, description="The protocol; None for the source's default.")
    thinking: ThinkingLevel | None = Field(default=None, description="The thinking level; None for the source's default.")

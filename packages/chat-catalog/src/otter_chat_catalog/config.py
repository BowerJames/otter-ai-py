"""The package's input contract: how a provider and a model are named to the catalog."""

from typing import Annotated

from pydantic import Field

__all__ = ["ModelId", "ProviderId"]

ProviderId = Annotated[str, Field(min_length=1, description="A provider's id, e.g. zai-coding-plan or openai.")]
ModelId = Annotated[str, Field(min_length=1, description="A model's id at its provider, e.g. glm-5.4.")]

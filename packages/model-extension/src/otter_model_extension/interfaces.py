"""What the extension builds models with.

By default the extension builds models with model-catalog's catalog, asking an ApiKeys lookup for
the key of the provider it builds for, each time it builds one: `async (provider) -> SecretStr |
None`, None meaning there is none. A lookup may also have `hint(provider) -> str`, which says how
to give a missing key; the extension adds it to the error.

Instead, the extension can be given a whole ModelSource, used as is: anything that builds a model
from a provider, a model, a protocol and a thinking level, such as model-catalog's Catalog
(`catalog(api_keys=...).model(...)`) or a stand-in that needs no keys or network.
"""

from typing import Protocol as Interface

from pydantic import SecretStr

from otter_agent_loop.interfaces import Model
from otter_model_catalog.config import ThinkingLevel
from otter_model_stream.conversation import Protocol

__all__ = ["ApiKeys", "ModelSource"]


class ModelSource(Interface):
    """Builds models, as model-catalog's Catalog does."""

    def model(
        self, provider: str, model: str, protocol: Protocol | None = None, thinking: ThinkingLevel | None = None
    ) -> Model:
        """`provider`'s `model` with this protocol and thinking level (None: the source's defaults)."""
        ...


class ApiKeys(Interface):
    """Looks up a provider's API key: None when it has none."""

    async def __call__(self, provider: str, /) -> SecretStr | None: ...

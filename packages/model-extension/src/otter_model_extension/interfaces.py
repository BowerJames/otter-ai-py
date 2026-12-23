"""What the extension builds models with: a catalog, and a lookup for the keys the catalog doesn't
hold.

A ModelCatalog names its providers and builds their models; model-catalog's `catalog(providers)`
is one, and whoever composes the agent chooses which providers it has. The extension never picks
providers itself.

The catalog holds no keys, so the extension asks an ApiKeys lookup for the key of the provider it
builds for, each time it builds one: `async (provider) -> SecretStr | None`, None meaning there is
none. A lookup may also have `hint(provider) -> str`, which says how to give a missing key; the
extension adds it to the error.
"""

from typing import Protocol as Interface

from pydantic import SecretStr

from otter_agent_loop.interfaces import Model
from otter_model_catalog.interfaces import ThinkingLevel

__all__ = ["ApiKeys", "ModelCatalog"]


class ModelCatalog(Interface):
    """Names its providers and builds their models, given each model's key."""

    def provider(self, provider_id: str, /) -> object:
        """The provider with this id; raises when the catalog doesn't have it."""
        ...

    def model(
        self, provider: str, model: str, *, protocol: str, api_key: SecretStr, thinking: ThinkingLevel | None = None
    ) -> Model:
        """`provider`'s `model` over `protocol` at `thinking` (None: no thinking settings)."""
        ...


class ApiKeys(Interface):
    """Looks up a provider's API key: None when it has none."""

    async def __call__(self, provider: str, /) -> SecretStr | None: ...

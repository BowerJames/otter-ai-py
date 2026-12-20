"""What the extension builds models with.

A ModelSource builds a model from a provider, a model, a protocol and a thinking level. That is
model-catalog's Catalog (`catalog().model(...)`), and the extension takes it through this Protocol
so anything of that shape will do: a catalog, or a stand-in that needs no keys or network.
"""

from typing import Protocol as Interface

from otter_agent_loop.interfaces import Model
from otter_model_catalog.config import ThinkingLevel
from otter_model_stream.conversation import Protocol

__all__ = ["ModelSource"]


class ModelSource(Interface):
    """Builds models, as model-catalog's Catalog does."""

    def model(
        self, provider: str, model: str, protocol: Protocol | None = None, thinking: ThinkingLevel | None = None
    ) -> Model:
        """`provider`'s `model` with this protocol and thinking level (None: the source's defaults)."""
        ...

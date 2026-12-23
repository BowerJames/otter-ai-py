"""The catalog: models chosen by provider, model, protocol and thinking level, routed to the provider
packages it is given. Async and CLI-free.

    catalog = Catalog([zai_coding_plan(), openai()])
    catalog.providers()                                   # ["zai-coding-plan", "openai"]
    catalog.models()                                      # every provider's models
    model = catalog.model("openai", "gpt-6-luna", protocol="chat-completions", api_key=key, thinking="low")

The catalog knows no provider itself: each is a provider package's provider (interfaces.py's
Provider), handed in. It routes `model()` to the provider with that id, which builds the model and
refuses what it can't: its models, protocols, thinking levels and overrides are its own to check,
and its errors are passed on as they are. The catalog itself refuses only a provider it wasn't
given, and two providers with one id. The key comes with each call: the catalog holds no secret
and reads no environment.

As components:

    factory: otter_model_catalog:catalog
    config:
      providers:
        - !component {factory: otter_zai_coding_plan:zai_coding_plan}
        - !component {factory: otter_openai:openai}

    factory: otter_model_catalog:model
    config:
      catalog: !ref model_catalog:catalog:both
      provider: zai-coding-plan
      model: glm-5.4
      protocol: chat-completions
      api_key: !secret ZAI_CODING_PLAN_API_KEY
      thinking: low                     # optional; so are overrides
"""

import difflib
from collections.abc import Mapping, Sequence
from typing import Annotated

from pydantic import Field, JsonValue, SecretStr

from otter_core.errors import OtterError
from otter_model_catalog.config import ModelId, ProviderId
from otter_model_catalog.interfaces import Provider, Summary, ThinkingLevel
from otter_model_stream.conversation import Protocol
from otter_model_stream.service import NeutralStreamer

__all__ = ["Catalog", "CatalogError", "catalog", "model"]


class CatalogError(OtterError):
    """A provider the catalog wasn't given, or two given with one id."""


class Catalog:
    """Providers by id, and models routed to them. Built by catalog."""

    def __init__(self, providers: Sequence[Provider]) -> None:
        self._providers: dict[str, Provider] = {}
        for provider in providers:
            if provider.id in self._providers:
                raise CatalogError(f"the catalog was given two providers with the id {provider.id!r}")
            self._providers[provider.id] = provider

    def providers(self) -> list[str]:
        """The providers' ids, in the order given."""
        return list(self._providers)

    def models(self, provider: str | None = None) -> list[Summary]:
        """`provider`'s models, or every provider's in the order given, as each lists them."""
        chosen = [self._provider(provider)] if provider is not None else list(self._providers.values())
        return [summary for each in chosen for summary in each.models()]

    def model(
        self,
        provider: str,
        model: str,
        *,
        protocol: Protocol,
        api_key: SecretStr,
        thinking: ThinkingLevel | None = None,
        overrides: Mapping[str, JsonValue] = {},  # noqa: B006  # only read
    ) -> NeutralStreamer:
        """`provider`'s `model` as a neutral model, built by the provider."""
        return self.provider(provider).model(
            model, protocol=protocol, api_key=api_key, thinking=thinking, overrides=overrides
        )

    def provider(self, provider_id: str) -> Provider:
        """The provider with this id."""
        return self._provider(provider_id)

    def _provider(self, provider_id: str) -> Provider:
        found = self._providers.get(provider_id)
        if found is None:
            raise CatalogError(f"the catalog has no provider {provider_id!r}{_did_you_mean(provider_id, list(self._providers))}")
        return found


def catalog(
    providers: Annotated[
        list[Provider],
        Field(description="Provider components, e.g. otter_zai_coding_plan:zai_coding_plan; each id once."),
    ],
) -> Catalog:
    """A catalog over these providers."""
    return Catalog(providers)


def model(
    catalog: Annotated[Catalog, Field(description="The catalog to take the model from (see catalog()).")],
    provider: ProviderId,
    model: ModelId,
    protocol: Annotated[Protocol, Field(description="The protocol to use; the provider says which it speaks.")],
    api_key: Annotated[SecretStr, Field(description="The provider's API key; give it with !secret NAME.")],
    thinking: Annotated[
        ThinkingLevel | None,
        Field(description="Thinking level, sent as the nearest the model supports. Omit to send nothing."),
    ] = None,
    overrides: Annotated[
        dict[str, JsonValue],
        Field(description="Streamer arguments applied last, over the provider's and the thinking level's."),
    ] = {},  # noqa: B006
) -> NeutralStreamer:
    """A model from the catalog: streams one turn of any conversation when called. Its arguments
    are checked now, so a mistake fails when the component is built."""
    return catalog.model(provider, model, protocol=protocol, api_key=api_key, thinking=thinking, overrides=overrides)


def _did_you_mean(name: str, choices: list[str]) -> str:
    if not choices:
        return ": it was given none"
    listed = choices[0] if len(choices) == 1 else f"{', '.join(choices[:-1])} and {choices[-1]}"
    close = difflib.get_close_matches(name, choices, n=1, cutoff=0.6)
    return f"; did you mean {close[0]!r}? It has {listed}" if close else f"; it has {listed}"

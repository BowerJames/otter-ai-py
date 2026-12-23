"""An agent-session extension that switches the session's model and keeps the switch in the session.

    session = await agent_session(model, store, [model_extension()])
    await session.command("model", "zai-coding-plan", "glm-5.4", "anthropic-messages", "low")
    await session.command("model")   # which model the session is on: the last switch, or None

- `model provider model protocol [thinking]` builds the model, switches the session to it with
  `set_model` (for the runs that start afterwards; a run in progress keeps its model), and keeps
  the switch as a `model_change` entry: the arguments (config.py's ModelChange), never the model.
  It returns that data. If the model can't be built, the command fails and nothing changes.
- `model` with no arguments returns the session's current switch, or None while the session is on
  the model its host gave, which the extension can't name.
- At setup the extension reads the store: if it has `model_change` entries, the last one is built
  again and the session starts on it (`set_model` at setup) instead of the host's model. One that
  can't be built, or doesn't fit, fails the build, naming the entry: the session never quietly
  runs on a model other than the one it recorded.

Models are built by a model-catalog catalog over the extension's `providers`: by default the
provider packages that ship, zai-coding-plan's and openai's; each knows its own models, protocols
and thinking. A provider the catalog doesn't have is refused before any key is looked up. The
extension asks its `api_keys` lookup for a provider's key each time it builds a model of that
provider (interfaces.py's ApiKeys), and gives it to the catalog with that one model; a provider
with no key fails the build of its models, saying how to give one. Two lookups ship here:

- `environment_api_keys()`, the default: the environment variable `api_key_variable(provider)`
  names (the provider id in capitals, each character that isn't a letter or digit an underscore,
  then `_API_KEY`: zai-coding-plan's is ZAI_CODING_PLAN_API_KEY). An empty one counts as unset.
  This is the one place in the workspace that reads a secret from the environment rather than from
  config; the value is read when a model is built, kept as a SecretStr and never logged.
- `given_api_keys(keys, fallback)`: keys by provider id (given with !secret in config), then the
  fallback lookup for the others, such as `environment_api_keys()`.

Each lookup logs where a key came from, never the key. Instead of `providers` and `api_keys`, the
extension can be given a whole `source` (interfaces.py's ModelSource), used as is: it then looks up
no keys.

In a scenario:

    extensions:
      - !component {factory: otter_model_extension:model_extension}   # keys from the environment
      - !component
        factory: otter_model_extension:model_extension
        config:
          api_keys: !component
            factory: otter_model_extension:given_api_keys
            config:
              keys: {zai-coding-plan: !secret ZAI_KEY}
              fallback: !component {factory: otter_model_extension:environment_api_keys}
"""

import logging
import os
import re
from collections.abc import Mapping
from typing import Annotated

from pydantic import Field, JsonValue, SecretStr, ValidationError

from otter_agent_loop.interfaces import Model
from otter_agent_session.interfaces import Extension, ExtensionCommandContext, ExtensionContext
from otter_core.errors import OtterError
from otter_model_catalog.interfaces import Provider, ThinkingLevel
from otter_model_catalog.service import Catalog
from otter_model_extension.config import MODEL_CHANGE, ModelChange
from otter_model_extension.interfaces import ApiKeys, ModelSource
from otter_model_stream.conversation import Protocol
from otter_openai.service import openai
from otter_zai_coding_plan.service import zai_coding_plan

__all__ = [
    "EnvironmentApiKeys",
    "GivenApiKeys",
    "ModelExtensionError",
    "api_key_variable",
    "default_providers",
    "environment_api_keys",
    "given_api_keys",
    "model_extension",
]

logger = logging.getLogger(__name__)


class ModelExtensionError(OtterError):
    """The extension can't switch to, or start on, the model asked for."""


# --- API keys --------------------------------------------------------------------------------


def api_key_variable(provider: Annotated[str, Field(min_length=1, description="A provider id.")]) -> str:
    """The environment variable that holds `provider`'s API key: zai-coding-plan's is
    ZAI_CODING_PLAN_API_KEY."""
    return re.sub(r"[^A-Za-z0-9]", "_", provider).upper() + "_API_KEY"


class EnvironmentApiKeys:
    """API keys from the environment, each under the variable api_key_variable names."""

    async def __call__(self, provider: str, /) -> SecretStr | None:
        name = api_key_variable(provider)
        value = os.environ.get(name, "")
        if not value:
            return None
        logger.info("API key for %s from %s", provider, name)
        return SecretStr(value)

    def hint(self, provider: str) -> str:
        return f"set {api_key_variable(provider)}"


def environment_api_keys() -> EnvironmentApiKeys:
    """API keys from the environment: zai-coding-plan's from ZAI_CODING_PLAN_API_KEY."""
    return EnvironmentApiKeys()


class GivenApiKeys:
    """API keys given by provider id, then the fallback lookup's."""

    def __init__(self, keys: Mapping[str, SecretStr], fallback: ApiKeys | None = None) -> None:
        if fallback is not None and not callable(fallback):
            raise ModelExtensionError(f"the fallback must be an API key lookup, not {type(fallback).__name__}")
        self._keys = {provider: key for provider, key in keys.items() if len(key)}  # an empty key is none
        self._fallback = fallback

    async def __call__(self, provider: str, /) -> SecretStr | None:
        if provider in self._keys:
            logger.info("API key for %s from the given keys", provider)
            return self._keys[provider]
        return await self._fallback(provider) if self._fallback is not None else None

    def hint(self, provider: str) -> str:
        fallback = _hint(self._fallback, provider) if self._fallback is not None else None
        return "give it in the given keys" + (f" or {fallback}" if fallback else "")


def given_api_keys(
    keys: Annotated[
        dict[str, SecretStr], Field(description="API keys by provider id, each given with !secret NAME.")
    ],
    fallback: Annotated[
        ApiKeys | None, Field(description="Where keys for other providers come from; None: nowhere.")
    ] = None,
) -> GivenApiKeys:
    """These API keys, then the fallback's for the other providers."""
    return GivenApiKeys(keys, fallback)


def _hint(keys: object, provider: str) -> str | None:
    hint = getattr(keys, "hint", None)
    return str(hint(provider)) if callable(hint) else None


# --- The extension ---------------------------------------------------------------------------


def _fit(problem: str, exc: ValidationError) -> ModelExtensionError:
    error = exc.errors()[0]
    where = ".".join(str(part) for part in error["loc"])
    return ModelExtensionError(f"{problem}: {where}: {error['msg']}" if where else f"{problem}: {error['msg']}")


def _because(exc: Exception) -> str:
    """An error as the reason for another: the extension's own say it all; others name their type."""
    return str(exc) if isinstance(exc, ModelExtensionError) else f"{type(exc).__name__}: {exc}"


def default_providers() -> list[Provider]:
    """The provider packages that ship: zai-coding-plan's and openai's."""
    return [zai_coding_plan(), openai()]


def model_extension(
    api_keys: Annotated[
        ApiKeys | None,
        Field(description="Where providers' API keys come from (see given_api_keys); None: the environment."),
    ] = None,
    source: Annotated[
        ModelSource | None,
        Field(description="Instead of providers and API keys, a whole source to build models with, used as is."),
    ] = None,
    providers: Annotated[
        list[Provider] | None,
        Field(description="Provider components to build models with; None: the ones that ship (zai-coding-plan, openai)."),
    ] = None,
) -> Extension:
    """An extension that registers the `model` command and starts the session on its last switch."""
    if source is not None and (api_keys is not None or providers is not None):
        raise ModelExtensionError(
            "model_extension takes providers and api_keys, or a source, not both: a source builds models "
            "with its own providers and keys"
        )
    if api_keys is not None and not callable(api_keys):
        raise ModelExtensionError(f"api_keys must be an API key lookup, not {type(api_keys).__name__}")
    keys: ApiKeys = api_keys if api_keys is not None else environment_api_keys()
    models = Catalog(providers if providers is not None else default_providers()) if source is None else None

    async def build(change: ModelChange) -> Model:
        """The model `change` names: from the source, or from the catalog with its provider's key."""
        if source is not None:
            return source.model(change.provider, change.model, change.protocol, change.thinking)
        assert models is not None
        provider = change.provider
        models.provider(provider)  # a provider it doesn't have fails before any key is looked up
        try:
            key = await keys(provider)
        except Exception as exc:
            raise ModelExtensionError(f"the API key lookup failed for {provider}: {type(exc).__name__}: {exc}") from exc
        if key is None:
            hint = _hint(keys, provider)
            raise ModelExtensionError(f"no API key for {provider}" + (f": {hint}" if hint else ""))
        return models.model(provider, change.model, protocol=change.protocol, api_key=key, thinking=change.thinking)

    async def model_extension(api: ExtensionContext) -> None:
        current: ModelChange | None = None
        entries = await api.store.entries()
        changes = [(position, entry) for position, entry in enumerate(entries) if entry.type == MODEL_CHANGE]
        if changes:
            position, entry = changes[-1]
            try:
                current = ModelChange.model_validate(entry.data)
            except ValidationError as exc:
                raise _fit(f"entries[{position}]: a {MODEL_CHANGE} entry's data doesn't fit", exc) from None
            name = f"{current.provider}/{current.model}"
            try:
                built = await build(current)
            except Exception as exc:
                raise ModelExtensionError(f"entries[{position}]: can't rebuild the model {name}: {_because(exc)}") from exc
            api.set_model(built)
            logger.info("starting on %s, from entries[%d]", name, position)

        async def model(
            context: ExtensionCommandContext,
            provider: str | None = None,
            model: str | None = None,
            protocol: Protocol | None = None,
            thinking: ThinkingLevel | None = None,
        ) -> dict[str, JsonValue] | None:
            nonlocal current
            if provider is None and model is None and protocol is None and thinking is None:
                return current.model_dump(mode="json") if current is not None else None
            if provider is None or model is None or protocol is None:
                raise ModelExtensionError(
                    "the model command takes a provider, a model and a protocol (then a thinking level, if any), "
                    "or nothing to say which model the session is on"
                )
            try:
                change = ModelChange(provider=provider, model=model, protocol=protocol, thinking=thinking)
            except ValidationError as exc:
                raise _fit("the model command's arguments don't fit", exc) from None
            built = await build(change)
            await context.agent.set_model(built)
            data = change.model_dump(mode="json")
            await context.append_entry(MODEL_CHANGE, data)
            current = change
            return data

        api.register_command("model", model)

    return model_extension

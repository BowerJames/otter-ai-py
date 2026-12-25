"""An chat-session extension that switches the session's model and keeps the switch in the session.

    session = await chat_session(model, store, [chat_model_extension(catalog([zai_coding_plan(), openai()]))])
    await session.command("model", "zai-coding-plan", "glm-5.4", "anthropic-messages", "low")
    await session.command("model")   # which model the session is on: the last switch, or None
    await session.command("thinking", "high")   # the same model at another thinking level
    await session.command("thinking")   # the level the session is on, or None

- `model provider model protocol thinking` builds the model, switches the session to it with
  `set_model` (for the runs that start afterwards; a run in progress keeps its model), and keeps
  the switch as a `model_change` entry: the arguments (config.py's ModelChange), never the model.
  It returns that data. If the model can't be built, the command fails and nothing changes.
- `model` with no arguments returns the session's current switch, or None while the session is on
  the model its host gave, which the extension can't name.
- `thinking level` is `model` again with the current switch's provider, model and protocol and this
  level: it builds, switches, keeps a whole `model_change` entry and returns its data in the same
  way. While the session is on its host's model there is no switch to change, so it is refused.
- `thinking` with no arguments returns the current switch's level, or None on the host's model.
- At setup the extension reads the store: if it has `model_change` entries, the last one is built
  again and the session starts on it (`set_model` at setup) instead of the host's model. One that
  can't be built, or doesn't fit, fails the build, naming the entry: the session never quietly
  runs on a model other than the one it recorded.

Models are built by the `catalog` the extension is given (interfaces.py's ModelCatalog, such as
chat-catalog's `catalog(providers)`): whoever composes the agent chooses its providers, and the
extension offers exactly those. It knows no provider itself. A provider the catalog doesn't have is
refused before any key is looked up. The catalog holds no keys: the extension asks its `api_keys`
lookup for a provider's key each time it builds a model of that provider (interfaces.py's ApiKeys),
and gives it to the catalog with that one model; a provider with no key fails the build of its
models, saying how to give one. Two lookups ship here:

- `environment_api_keys()`, the default: the environment variable `api_key_variable(provider)`
  names (the provider id in capitals, each character that isn't a letter or digit an underscore,
  then `_API_KEY`: zai-coding-plan's is ZAI_CODING_PLAN_API_KEY). An empty one counts as unset.
  This is the one place in the workspace that reads a secret from the environment rather than from
  config; the value is read when a model is built, kept as a SecretStr and never logged.
- `given_api_keys(keys, fallback)`: keys by provider id (given with !secret in config), then the
  fallback lookup for the others, such as `environment_api_keys()`.

Each lookup logs where a key came from, never the key.

In a scenario, with a `catalog` component (the same one can build the session's starting model):

    extensions:
      - !component                                                     # keys from the environment
        factory: otter_chat_model_extension:chat_model_extension
        config: {catalog: !id catalog}
      - !component
        factory: otter_chat_model_extension:chat_model_extension
        config:
          catalog: !id catalog
          api_keys: !component
            factory: otter_chat_model_extension:given_api_keys
            config:
              keys: {zai-coding-plan: !secret ZAI_KEY}
              fallback: !component {factory: otter_chat_model_extension:environment_api_keys}
"""

import logging
import os
import re
from collections.abc import Mapping
from typing import Annotated

from pydantic import Field, JsonValue, SecretStr, ValidationError

from otter_chat_catalog.interfaces import ThinkingLevel
from otter_chat_loop.interfaces import Model
from otter_chat_model_extension.config import MODEL_CHANGE, ModelChange
from otter_chat_model_extension.interfaces import ApiKeys, ModelCatalog
from otter_chat_session.interfaces import Extension, ExtensionCommandContext, ExtensionContext
from otter_core.errors import OtterError

__all__ = [
    "ChatModelExtensionError",
    "EnvironmentApiKeys",
    "GivenApiKeys",
    "api_key_variable",
    "chat_model_extension",
    "environment_api_keys",
    "given_api_keys",
]

logger = logging.getLogger(__name__)


class ChatModelExtensionError(OtterError):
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
            raise ChatModelExtensionError(f"the fallback must be an API key lookup, not {type(fallback).__name__}")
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


def _fit(problem: str, exc: ValidationError) -> ChatModelExtensionError:
    error = exc.errors()[0]
    where = ".".join(str(part) for part in error["loc"])
    return ChatModelExtensionError(f"{problem}: {where}: {error['msg']}" if where else f"{problem}: {error['msg']}")


def _because(exc: Exception) -> str:
    """An error as the reason for another: the extension's own say it all; others name their type."""
    return str(exc) if isinstance(exc, ChatModelExtensionError) else f"{type(exc).__name__}: {exc}"


def chat_model_extension(
    catalog: Annotated[
        ModelCatalog,
        Field(description="The catalog to build models with (chat-catalog's catalog): its providers are the ones offered."),
    ],
    api_keys: Annotated[
        ApiKeys | None,
        Field(description="Where providers' API keys come from (see given_api_keys); None: the environment."),
    ] = None,
) -> Extension:
    """An extension that registers the `model` and `thinking` commands and starts the session on its last switch."""
    given: object = catalog  # the runtime guard: a Protocol isn't checked when the config is
    if not (callable(getattr(given, "provider", None)) and callable(getattr(given, "model", None))):
        raise ChatModelExtensionError(
            f"catalog must be a model catalog (with provider() and model()), not {type(given).__name__}"
        )
    if api_keys is not None and not callable(api_keys):
        raise ChatModelExtensionError(f"api_keys must be an API key lookup, not {type(api_keys).__name__}")
    keys: ApiKeys = api_keys if api_keys is not None else environment_api_keys()

    async def build(change: ModelChange) -> Model:
        """The model `change` names, from the catalog with its provider's key."""
        provider = change.provider
        catalog.provider(provider)  # a provider it doesn't have fails before any key is looked up
        try:
            key = await keys(provider)
        except Exception as exc:
            raise ChatModelExtensionError(f"the API key lookup failed for {provider}: {type(exc).__name__}: {exc}") from exc
        if key is None:
            hint = _hint(keys, provider)
            raise ChatModelExtensionError(f"no API key for {provider}" + (f": {hint}" if hint else ""))
        return catalog.model(provider, change.model, protocol=change.protocol, api_key=key, thinking=change.thinking)

    async def chat_model_extension(api: ExtensionContext) -> None:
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
                raise ChatModelExtensionError(f"entries[{position}]: can't rebuild the model {name}: {_because(exc)}") from exc
            api.set_model(built)
            logger.info("starting on %s, from entries[%d]", name, position)

        async def switch(context: ExtensionCommandContext, change: ModelChange) -> dict[str, JsonValue]:
            """Build the model `change` names, move the session to it, and keep the switch."""
            nonlocal current
            built = await build(change)
            await context.agent.set_model(built)
            data = change.model_dump(mode="json")
            await context.append_entry(MODEL_CHANGE, data)
            current = change
            return data

        async def model(
            context: ExtensionCommandContext,
            provider: str | None = None,
            model: str | None = None,
            protocol: str | None = None,
            thinking: ThinkingLevel | None = None,
        ) -> dict[str, JsonValue] | None:
            if provider is None and model is None and protocol is None and thinking is None:
                return current.model_dump(mode="json") if current is not None else None
            if provider is None or model is None or protocol is None or thinking is None:
                raise ChatModelExtensionError(
                    "the model command takes a provider, a model, a protocol and a thinking level, "
                    "or nothing to say which model the session is on"
                )
            try:
                change = ModelChange(provider=provider, model=model, protocol=protocol, thinking=thinking)
            except ValidationError as exc:
                raise _fit("the model command's arguments don't fit", exc) from None
            return await switch(context, change)

        async def thinking(context: ExtensionCommandContext, level: ThinkingLevel | None = None) -> JsonValue:
            if level is None:
                return current.thinking if current is not None else None
            if current is None:
                raise ChatModelExtensionError(
                    "the thinking command changes the level of a model chosen with the model command, and the "
                    "session is on the model its host gave: choose one with the model command first"
                )
            try:
                change = ModelChange.model_validate({**current.model_dump(), "thinking": level})
            except ValidationError as exc:
                raise _fit("the thinking command's level doesn't fit", exc) from None
            return await switch(context, change)

        api.register_command("model", model)
        api.register_command("thinking", thinking)

    return chat_model_extension

"""An agent-session extension that switches the session's model and keeps the switch in the session.

    session = await agent_session(model, store, [model_extension(catalog())])
    await session.command("model", "zai-coding-plan", "glm-5.4", "anthropic-messages", "low")
    await session.command("model")   # which model the session is on: the last switch, or None

- `model provider model [protocol] [thinking]` builds the model through the source (model-catalog's
  catalog, or anything shaped like it: interfaces.py), switches the session to it with
  `set_model` (for the runs that start afterwards; a run in progress keeps its model), and keeps
  the switch as a `model_change` entry: the arguments (config.py's ModelChange), never the model.
  It returns that data. A source that can't build the model fails the command, and nothing changes.
- `model` with no arguments returns the session's current switch, or None while the session is on
  the model its host gave, which the extension can't name.
- At setup the extension reads the store: if it has `model_change` entries, the last one is built
  again and the session starts on it (`set_model` at setup) instead of the host's model. One that
  can't be built, or doesn't fit, fails the build, naming the entry: the session never quietly
  runs on a model other than the one it recorded.

In a scenario:

    components:
      catalog: !component {factory: otter_model_catalog:catalog, config: {api_keys: {...}}}
      session: !component
        factory: otter_agent_session:agent_session
        config:
          model: !component {factory: otter_model_catalog:model, config: {catalog: !id catalog, ...}}
          store: !id store
          extensions: [!component {factory: otter_model_extension:model_extension, config: {source: !id catalog}}]
"""

import logging
from typing import Annotated

from otter_agent_session.interfaces import Extension, ExtensionCommandContext, ExtensionContext
from otter_core.errors import OtterError
from otter_model_catalog.config import ThinkingLevel
from otter_model_extension.config import MODEL_CHANGE, ModelChange
from otter_model_extension.interfaces import ModelSource
from otter_model_stream.conversation import Protocol
from pydantic import Field, JsonValue, ValidationError

__all__ = ["ModelExtensionError", "model_extension"]

logger = logging.getLogger(__name__)


class ModelExtensionError(OtterError):
    """The extension can't switch to, or start on, the model asked for."""


def _fit(problem: str, exc: ValidationError) -> ModelExtensionError:
    error = exc.errors()[0]
    where = ".".join(str(part) for part in error["loc"])
    return ModelExtensionError(f"{problem}: {where}: {error['msg']}" if where else f"{problem}: {error['msg']}")


def model_extension(
    source: Annotated[
        ModelSource,
        Field(description="What models are built with: model-catalog's catalog, or anything of its shape."),
    ],
) -> Extension:
    """An extension that registers the `model` command and starts the session on its last switch."""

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
                built = source.model(current.provider, current.model, current.protocol, current.thinking)
            except Exception as exc:
                raise ModelExtensionError(
                    f"entries[{position}]: can't rebuild the model {name}: {type(exc).__name__}: {exc}"
                ) from exc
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
            if provider is None or model is None:
                raise ModelExtensionError(
                    "the model command takes a provider and a model, or nothing to say which model the session is on"
                )
            try:
                change = ModelChange(provider=provider, model=model, protocol=protocol, thinking=thinking)
            except ValidationError as exc:
                raise _fit("the model command's arguments don't fit", exc) from None
            built = source.model(change.provider, change.model, change.protocol, change.thinking)
            await context.agent.set_model(built)
            data = change.model_dump(mode="json")
            await context.append_entry(MODEL_CHANGE, data)
            current = change
            return data

        api.register_command("model", model)

    return model_extension

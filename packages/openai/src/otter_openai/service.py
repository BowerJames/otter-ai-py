"""OpenAI as a provider: its current chat models over chat-completions or openai-responses.

    provider = openai()
    provider.models()                                        # the models model() builds
    model = provider.model("gpt-6-luna", protocol="openai-responses", api_key=key, thinking="low")

`model()` gives a neutral model (model-stream's NeutralStreamer) through the protocol's streamer,
with what this package knows of OpenAI: its endpoint, its settings, and how a thinking level is sent.
Every model is offered over both protocols. Over chat-completions, some models refuse tools while
they think (gpt-6-luna says to set reasoning_effort none); openai-responses takes both, carrying the
reasoning across tool turns, so it is the one to use for thinking with tools. The key comes
with each call, so the provider reads no environment and holds no secret. `overrides` are the
streamer's own arguments, applied last over OpenAI's settings, objects merged key by key; they may
change `base_url` (a proxy, a test server), never the model or the key, which are model()'s own. An
override of `reasoning_effort` itself replaces what the level would send.

The models come from models-dev's shipped copy of models.dev (config.py's MODELS_DEV_QUERY), read
when the provider is made; nothing is read from the network. Only current chat models are built and
listed: embedding and image models can't chat, and models.dev's deprecated models are refused.

No token limit is set: OpenAI's reasoning models count reasoning against the limit
(max_completion_tokens, max_output_tokens), so a default limit could cut an answer off. Overrides
can set one.

Thinking, on the shared scale (none, minimal, low, medium, high, xhigh, max), is sent as
`reasoning_effort`: the nearest of the model's effort levels (a tie goes to the higher). A model that
can't turn thinking off is sent its lowest effort for none; a model that doesn't reason is sent
nothing. What a level became, and why, is logged at INFO when the model is made.
"""

import copy
import difflib
import logging
from collections.abc import Mapping
from typing import Final

from pydantic import JsonValue, SecretStr, ValidationError

from otter_chat_completions.service import chat_completions_streamer
from otter_core.errors import OtterError
from otter_model_stream.conversation import Protocol
from otter_model_stream.service import NeutralStreamer, ProtocolStreamer, neutral_streamer
from otter_models_dev.service import ModelsDev, models_dev
from otter_openai_responses.service import openai_responses_streamer
from otter_openai.config import (
    MODELS_DEV_QUERY,
    PROVIDER_ID,
    THINKING_LEVELS,
    ModelSummary,
    OpenAIData,
    OpenAIModel,
    ThinkingLevel,
)

__all__ = ["OpenAIProvider", "OpenAIProviderError", "openai"]

logger = logging.getLogger(__name__)

JsonObject = dict[str, JsonValue]

BASE_URL = "https://api.openai.com/v1"
"""OpenAI's API; models.dev lists none for OpenAI."""

PROTOCOLS: Final[tuple[Protocol, ...]] = ("chat-completions", "openai-responses")

SETTINGS: Final[dict[Protocol, JsonObject]] = {
    "chat-completions": {
        "max_retries": 2,
        "stream_options": {"include_usage": True},  # token usage at the end of the stream
    },
    "openai-responses": {
        "max_retries": 2,  # usage always comes at the end of a response
    },
}
"""OpenAI's settings for each protocol: its streamer's arguments, by their own names. The SDK's own
timeout (10 minutes) is kept, which suits long reasoning. Both streamers take thinking as
`reasoning_effort`."""

RESERVED = ("api_key", "model")


class OpenAIProviderError(OtterError):
    """A model, protocol, thinking level or override OpenAI's provider can't use."""


class OpenAIProvider:
    """OpenAI's current chat models, made into neutral models. Built by openai."""

    id: Final = PROVIDER_ID

    def __init__(self, data: OpenAIData) -> None:
        self._data = data

    def models(self) -> list[ModelSummary]:
        """The models model() builds, by id: current chat models."""
        return [_summary(self._data.models[model_id]) for model_id in sorted(self._buildable())]

    def model(
        self,
        model: str,
        *,
        protocol: Protocol,
        api_key: SecretStr,
        thinking: ThinkingLevel | None = None,
        overrides: Mapping[str, JsonValue] = {},  # noqa: B006  # only read
    ) -> NeutralStreamer:
        """`model` as a neutral model over `protocol` (chat-completions or openai-responses), at
        `thinking` (None sends no thinking settings), with `overrides` applied last."""
        found = self._data.models.get(model)
        if found is None:
            raise OpenAIProviderError(f"{PROVIDER_ID} has no model {model!r}{_did_you_mean(model, self._buildable())}")
        if not _chats(found):
            raise OpenAIProviderError(f"{PROVIDER_ID}'s {model} is an {found.type} model; model() gives chat models only")
        if _deprecated(found):
            raise OpenAIProviderError(f"{PROVIDER_ID}'s {model} is deprecated; model() builds current models only")
        given: object = protocol  # the runtime guards: callers may pass any text
        if given not in PROTOCOLS:
            raise OpenAIProviderError(f"{PROVIDER_ID} speaks {' or '.join(PROTOCOLS)}, not {given!r}")
        level: object = thinking
        if level is not None and level not in THINKING_LEVELS:
            raise OpenAIProviderError(f"thinking must be one of {', '.join(THINKING_LEVELS)}, not {level!r}")
        if reserved := [name for name in RESERVED if name in overrides]:
            raise OpenAIProviderError(f"overrides can't set {' or '.join(reserved)}: they are model()'s own arguments")

        patch, said = _thinking(found, thinking)
        if taken := sorted(patch.keys() & overrides.keys()):  # an override of the setting itself replaces it
            patch = {key: value for key, value in patch.items() if key not in taken}
            said = f"{said}, replaced by the overrides' {', '.join(taken)}"
        arguments = _merged(_merged(SETTINGS[protocol], patch), overrides)
        arguments.setdefault("base_url", BASE_URL)
        logger.info("%s: %s over %s, %s", PROVIDER_ID, model, protocol, said)
        try:
            return neutral_streamer(_streamer(protocol, api_key, model, arguments))
        except (TypeError, ValidationError) as exc:
            raise OpenAIProviderError(f"{model} over {protocol}: the streamer refused the arguments: {exc}") from exc

    def _buildable(self) -> list[str]:
        return [model.id for model in self._data.models.values() if _chats(model) and not _deprecated(model)]


def openai() -> OpenAIProvider:
    """OpenAI: its current chat models over chat-completions or openai-responses."""
    return OpenAIProvider(_read(models_dev()))


def _streamer(protocol: Protocol, api_key: SecretStr, model: str, arguments: JsonObject) -> ProtocolStreamer:
    """The protocol's streamer; it checks the arguments itself."""
    if protocol == "openai-responses":
        return openai_responses_streamer(api_key=api_key, model=model, **arguments)  # type: ignore[arg-type]
    return chat_completions_streamer(api_key=api_key, model=model, **arguments)  # type: ignore[arg-type]


# --- Models --------------------------------------------------------------------------------


def _chats(model: OpenAIModel) -> bool:
    """Whether the model is a chat model: models.dev gives a type only to other kinds."""
    return model.type in (None, "chat")


def _deprecated(model: OpenAIModel) -> bool:
    return model.status == "deprecated"


def _summary(model: OpenAIModel) -> ModelSummary:
    return ModelSummary(
        id=model.id,
        name=model.name,
        protocols=list(PROTOCOLS),
        reasoning=model.reasoning,
        efforts=_efforts(model),
        tool_call=model.tool_call,
        context=model.limit.context,
        output=model.limit.output,
    )


# --- Thinking ------------------------------------------------------------------------------


def _thinking(model: OpenAIModel, level: ThinkingLevel | None) -> tuple[JsonObject, str]:
    """The arguments that send `level` for `model`, and what was done, for the log."""
    if level is None:
        return {}, "no thinking settings"
    if not model.reasoning:
        return {}, f"thinking {level}: nothing sent, {model.id} does not reason"
    efforts = _efforts(model)
    if not efforts:
        return {}, f"thinking {level}: nothing sent, {model.id} lists no effort levels"
    if level == "none" and "none" not in efforts:
        lowest = efforts[0]
        return (
            {"reasoning_effort": lowest},
            f"thinking none: reasoning_effort {lowest} ({model.id} can't turn thinking off; used the lowest effort)",
        )
    chosen = _nearest(level, efforts if level == "none" else [effort for effort in efforts if effort != "none"])
    return {"reasoning_effort": chosen}, f"thinking {level}: reasoning_effort {chosen}"


def _efforts(model: OpenAIModel) -> list[ThinkingLevel]:
    listed = {value for option in model.reasoning_options for value in option.values}
    return [level for level in THINKING_LEVELS if level in listed]


def _nearest(level: ThinkingLevel, candidates: list[ThinkingLevel]) -> ThinkingLevel:
    """The candidate closest to `level` on the scale; a tie goes to the higher one."""
    rank = THINKING_LEVELS.index
    return min(candidates, key=lambda value: (abs(rank(value) - rank(level)), -rank(value)))


# --- Helpers -------------------------------------------------------------------------------


def _read(source: ModelsDev) -> OpenAIData:
    part = source.query(MODELS_DEV_QUERY)
    found = part.get(PROVIDER_ID) if isinstance(part, dict) else None
    if not isinstance(found, dict) or found.get("models") is None:  # jq gives {models: null} for none
        raise OpenAIProviderError(f"models-dev's copy has no {PROVIDER_ID}: update it with scripts/update_models_dev.py")
    try:
        return OpenAIData.model_validate(found)
    except ValidationError as exc:
        raise OpenAIProviderError(f"models-dev's {PROVIDER_ID} isn't what this package reads: {exc}") from exc


def _merged(base: Mapping[str, JsonValue], changes: Mapping[str, JsonValue]) -> JsonObject:
    """`base` with `changes` applied: objects merge key by key, anything else replaces."""
    merged = copy.deepcopy(dict(base))
    for key, value in changes.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, Mapping):
            merged[key] = _merged(current, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _did_you_mean(name: str, choices: list[str]) -> str:
    close = difflib.get_close_matches(name, choices, n=3, cutoff=0.6)
    if not close:
        return "; models() lists the ones it has"
    return f"; did you mean {', '.join(repr(choice) for choice in close)}?"

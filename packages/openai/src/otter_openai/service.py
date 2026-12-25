"""OpenAI as a provider: its current chat models over chat-completions or openai-responses.

    provider = openai()
    provider.chat_models()                                   # the models chat_model() builds
    model = provider.chat_model("gpt-6-luna", protocol="openai-responses", api_key=key, thinking="low")

`chat_model()` gives a model (chat-stream's Model) built from the protocol package's parts, with what
this package knows of OpenAI: its endpoint, its client options and request settings, and how a
thinking level is sent. OpenAI speaks each protocol's standard, so over chat-completions it states
the STANDARD dialect: no departures. Reasoning a model produces is tagged with the origin
`openai/<protocol>`.
Every model is offered over both protocols. Over chat-completions, some models refuse tools while
they think (gpt-6-luna says to set reasoning_effort none); openai-responses takes both, carrying the
reasoning across tool turns, so it is the one to use for thinking with tools. The key comes
with each call, so the provider reads no environment and holds no secret. `overrides` are request
fields, applied last over OpenAI's settings, objects merged key by key; they can't set the model or
the key, which are chat_model()'s own. An override of the thinking field itself (`reasoning_effort`,
`reasoning`) replaces what the level would send. The endpoint is the provider's own:
`openai(base_url=...)` points it elsewhere (a proxy, a test server).

The models come from models-dev's shipped copy of models.dev (config.py's MODELS_DEV_QUERY), read
when the provider is made; nothing is read from the network. Only current chat models are built and
listed: embedding and image models can't chat, and models.dev's deprecated models are refused.

No token limit is set: OpenAI's reasoning models count reasoning against the limit
(max_completion_tokens, max_output_tokens), so a default limit could cut an answer off. Overrides
can set one.

Thinking, on the shared scale (none, minimal, low, medium, high, xhigh, max), is sent as an effort
(chat-completions' `reasoning_effort`, openai-responses' `reasoning.effort`): the nearest of the
model's effort levels (a tie goes to the higher). A model that
can't turn thinking off is sent its lowest effort for none; a model that doesn't reason is sent
nothing. What a level became, and why, is logged at INFO when the model is made.
"""

import copy
import difflib
import logging
from collections.abc import Mapping
from typing import Annotated, Final

from pydantic import Field, HttpUrl, JsonValue, SecretStr, ValidationError

from otter_chat_completions import service as chat_completions
from otter_chat_completions.config import STANDARD
from otter_chat_stream.service import Model
from otter_core.errors import OtterError
from otter_models_dev.service import ModelsDev, models_dev
from otter_openai.config import (
    MODELS_DEV_QUERY,
    PROTOCOLS,
    PROVIDER_ID,
    Protocol,
    THINKING_LEVELS,
    ModelSummary,
    OpenAIData,
    OpenAIModel,
    ThinkingLevel,
)
from otter_openai_responses import service as openai_responses

__all__ = ["OpenAIProvider", "OpenAIProviderError", "openai"]

logger = logging.getLogger(__name__)

JsonObject = dict[str, JsonValue]

BASE_URL = "https://api.openai.com/v1"
"""OpenAI's API; models.dev lists none for OpenAI."""

TIMEOUT: Final = 600.0
MAX_RETRIES: Final = 2
"""How the SDK client talks to OpenAI: the SDK's own timeout (10 minutes), which suits long
reasoning, and its retries."""

SETTINGS: Final[dict[Protocol, JsonObject]] = {
    "chat-completions": {
        "stream_options": {"include_usage": True},  # token usage at the end of the stream
    },
    "openai-responses": {},  # usage always comes at the end of a response
}
"""OpenAI's request settings for each protocol, sent on every call."""

RESERVED = ("api_key", "model", "base_url")


class OpenAIProviderError(OtterError):
    """A model, protocol, thinking level or override OpenAI's provider can't use."""


class OpenAIProvider:
    """OpenAI's current chat models, made into models. Built by openai."""

    id: Final = PROVIDER_ID

    def __init__(self, data: OpenAIData, base_url: str = BASE_URL) -> None:
        self._data = data
        self._base_url = base_url

    def chat_models(self) -> list[ModelSummary]:
        """The models chat_model() builds, by id: current chat models."""
        return [_summary(self._data.models[model_id]) for model_id in sorted(self._buildable())]

    def chat_model(
        self,
        model: str,
        *,
        protocol: str,
        api_key: SecretStr,
        thinking: ThinkingLevel | None = None,
        overrides: Mapping[str, JsonValue] = {},  # noqa: B006  # only read
    ) -> Model:
        """`model` over `protocol` (chat-completions or openai-responses), at
        `thinking` (None sends no thinking settings), with `overrides` applied last."""
        found = self._data.models.get(model)
        if found is None:
            raise OpenAIProviderError(f"{PROVIDER_ID} has no model {model!r}{_did_you_mean(model, self._buildable())}")
        if not _chats(found):
            raise OpenAIProviderError(f"{PROVIDER_ID}'s {model} is an {found.type} model; chat_model() gives chat models only")
        if _deprecated(found):
            raise OpenAIProviderError(f"{PROVIDER_ID}'s {model} is deprecated; chat_model() builds current models only")
        if protocol not in PROTOCOLS:
            raise OpenAIProviderError(f"{PROVIDER_ID} speaks {' or '.join(PROTOCOLS)}, not {protocol!r}")
        level: object = thinking
        if level is not None and level not in THINKING_LEVELS:
            raise OpenAIProviderError(f"thinking must be one of {', '.join(THINKING_LEVELS)}, not {level!r}")
        if reserved := [name for name in RESERVED if name in overrides]:
            raise OpenAIProviderError(
                f"overrides can't set {' or '.join(reserved)}: the model and key are chat_model()'s own arguments, "
                "and the endpoint openai(base_url=...)'s"
            )

        patch, said = _thinking(found, protocol, thinking)
        if taken := sorted(patch.keys() & overrides.keys()):  # an override of the setting itself replaces it
            patch = {key: value for key, value in patch.items() if key not in taken}
            said = f"{said}, replaced by the overrides' {', '.join(taken)}"
        settings = {"model": model, **_merged(_merged(SETTINGS[protocol], patch), overrides)}
        logger.info("%s: %s over %s, %s", PROVIDER_ID, model, protocol, said)
        origin = f"{PROVIDER_ID}/{protocol}"
        try:
            if protocol == "openai-responses":
                return openai_responses.OpenAIResponsesModel(
                    openai_responses.Transport(base_url=self._base_url, api_key=api_key, timeout=TIMEOUT, max_retries=MAX_RETRIES),
                    settings=settings,
                    origin=origin,
                )
            return chat_completions.ChatCompletionsModel(
                chat_completions.Transport(base_url=self._base_url, api_key=api_key, timeout=TIMEOUT, max_retries=MAX_RETRIES),
                settings=settings,
                origin=origin,
                dialect=STANDARD,  # OpenAI's chat API is the standard as written: no departures
            )
        except (chat_completions.ChatCompletionsError, openai_responses.OpenAIResponsesError) as exc:
            raise OpenAIProviderError(f"{model} over {protocol}: {exc}") from exc

    def _buildable(self) -> list[str]:
        return [model.id for model in self._data.models.values() if _chats(model) and not _deprecated(model)]


def openai(
    base_url: Annotated[HttpUrl | None, Field(description="An endpoint in place of OpenAI's: a proxy or a test server.")] = None,
) -> OpenAIProvider:
    """OpenAI: its current chat models over chat-completions or openai-responses."""
    return OpenAIProvider(_read(models_dev()), str(base_url) if base_url is not None else BASE_URL)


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


def _thinking(model: OpenAIModel, protocol: Protocol, level: ThinkingLevel | None) -> tuple[JsonObject, str]:
    """The request fields that send `level` for `model` over `protocol`, and what was done, for the log."""
    if level is None:
        return {}, "no thinking settings"
    if not model.reasoning:
        return {}, f"thinking {level}: nothing sent, {model.id} does not reason"
    efforts = _efforts(model)
    if not efforts:
        return {}, f"thinking {level}: nothing sent, {model.id} lists no effort levels"
    if level == "none" and "none" not in efforts:
        lowest = efforts[0]
        patch, field = _effort(protocol, lowest)
        return patch, f"thinking none: {field} {lowest} ({model.id} can't turn thinking off; used the lowest effort)"
    chosen = _nearest(level, efforts if level == "none" else [effort for effort in efforts if effort != "none"])
    patch, field = _effort(protocol, chosen)
    return patch, f"thinking {level}: {field} {chosen}"


def _effort(protocol: Protocol, effort: ThinkingLevel) -> tuple[JsonObject, str]:
    """The request field each protocol takes an effort in, and its name for the log."""
    if protocol == "openai-responses":
        return {"reasoning": {"effort": effort}}, "reasoning.effort"
    return {"reasoning_effort": effort}, "reasoning_effort"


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
        return "; chat_models() lists the ones it has"
    return f"; did you mean {', '.join(repr(choice) for choice in close)}?"

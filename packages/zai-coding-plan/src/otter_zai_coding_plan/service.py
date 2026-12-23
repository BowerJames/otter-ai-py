"""Z.ai's GLM Coding Plan as a provider: its models over chat-completions or anthropic-messages.

    zai = zai_coding_plan()
    zai.models()                                            # the plan's models
    model = zai.model("glm-5.4", protocol="chat-completions", api_key=key, thinking="low")

`model()` gives a neutral model (model-stream's NeutralStreamer) through the protocol package's
streamer, with what this package knows of Z.ai: each endpoint, its settings, and how a thinking
level is sent over each protocol. The protocol is always the caller's choice; the key comes with
each call, so the provider reads no environment and holds no secret. `overrides` are the
streamer's own arguments, applied last over Z.ai's settings, objects merged key by key; they may
change `base_url` (a proxy, a test server), never the model or the key, which are model()'s own.
An override of the thinking argument itself (`reasoning_effort`, `thinking`) replaces what the
level would send rather than merging into it.

The models come from models-dev's shipped copy of models.dev (config.py's MODELS_DEV_QUERY),
read when the provider is made; nothing is read from the network.

Thinking, on the shared scale (none, minimal, low, medium, high, xhigh, max):

- chat-completions sends `reasoning_effort`, the nearest of the model's effort levels (a tie goes
  to the higher). glm models can't turn thinking off this way, so none sends the lowest effort.
- anthropic-messages: Z.ai's endpoint ignores effort levels and budgets but honours thinking on
  and off (checked live). So none turns thinking off, and every other level turns it on with that
  level's token budget, kept below the max_tokens actually sent (overrides included), as the API
  requires.

What a level became, and why, is logged at INFO when the model is made.
"""

import copy
import difflib
import logging
from collections.abc import Mapping
from typing import Final

from pydantic import JsonValue, SecretStr, ValidationError

from otter_anthropic_messages.service import anthropic_messages_streamer
from otter_chat_completions.service import chat_completions_streamer
from otter_core.errors import OtterError
from otter_model_stream.conversation import Protocol
from otter_model_stream.service import NeutralStreamer, neutral_streamer
from otter_models_dev.service import ModelsDev, models_dev
from otter_zai_coding_plan.config import (
    MODELS_DEV_QUERY,
    PROVIDER_ID,
    THINKING_LEVELS,
    ModelSummary,
    ThinkingLevel,
    ZaiData,
    ZaiModel,
)

__all__ = ["ZaiCodingPlan", "ZaiCodingPlanError", "zai_coding_plan"]

logger = logging.getLogger(__name__)

JsonObject = dict[str, JsonValue]

ANTHROPIC_BASE_URL = "https://api.z.ai/api/anthropic"
"""Z.ai's Anthropic-compatible endpoint; models.dev lists only the OpenAI-compatible one."""

PROTOCOLS: Final[tuple[Protocol, ...]] = ("chat-completions", "anthropic-messages")
"""What Z.ai speaks: its own list, not every protocol model-stream knows."""

SETTINGS: Final[dict[Protocol, JsonObject]] = {
    "chat-completions": {
        "timeout": 120,
        "max_retries": 2,
        "max_tokens": 4096,
        "stream_options": {"include_usage": True},
        "extra_body": {"tool_stream": True},  # stream tool-call arguments as they are generated
    },
    "anthropic-messages": {
        "timeout": 120,
        "max_retries": 2,
        "max_tokens": 4096,
        # Automatic caching of the growing conversation; Z.ai honours only 1h entries (checked live).
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
    },
}
"""Z.ai's settings for each protocol: the streamer's arguments, by their own names."""

BUDGETS: Final[dict[ThinkingLevel, int]] = {
    "minimal": 1024,
    "low": 2048,
    "medium": 8192,
    "high": 16384,
    "xhigh": 32768,
    "max": 65536,
}
"""The token budget each level turns thinking on with over anthropic-messages."""

RESERVED = ("api_key", "model")


class ZaiCodingPlanError(OtterError):
    """A model, protocol, thinking level or override the plan can't use."""


class ZaiCodingPlan:
    """The plan's models, made into neutral models. Built by zai_coding_plan."""

    id: Final = PROVIDER_ID

    def __init__(self, data: ZaiData) -> None:
        self._data = data

    def models(self) -> list[ModelSummary]:
        """The plan's models, by id."""
        return [_summary(self._data.models[model_id]) for model_id in sorted(self._data.models)]

    def model(
        self,
        model: str,
        *,
        protocol: Protocol,
        api_key: SecretStr,
        thinking: ThinkingLevel | None = None,
        overrides: Mapping[str, JsonValue] = {},  # noqa: B006  # only read
    ) -> NeutralStreamer:
        """`model` as a neutral model over `protocol`, at `thinking` (None sends no thinking
        settings), with `overrides` applied last."""
        found = self._data.models.get(model)
        if found is None:
            raise ZaiCodingPlanError(f"{PROVIDER_ID} has no model {model!r}{_did_you_mean(model, self._data.models)}")
        given: object = protocol  # the runtime guards: callers may pass any text
        if given not in PROTOCOLS:
            raise ZaiCodingPlanError(f"{PROVIDER_ID} speaks {' or '.join(PROTOCOLS)}, not {given!r}")
        level: object = thinking
        if level is not None and level not in THINKING_LEVELS:
            raise ZaiCodingPlanError(f"thinking must be one of {', '.join(THINKING_LEVELS)}, not {level!r}")
        if reserved := [name for name in RESERVED if name in overrides]:
            raise ZaiCodingPlanError(f"overrides can't set {' or '.join(reserved)}: they are model()'s own arguments")

        settings = _merged(SETTINGS[protocol], overrides)  # what will be sent, to fit thinking to it
        patch, said = _thinking(found, protocol, thinking, settings)
        if taken := sorted(patch.keys() & overrides.keys()):  # an override of the setting itself replaces it
            patch = {key: value for key, value in patch.items() if key not in taken}
            said = f"{said}, replaced by the overrides' {', '.join(taken)}"
        arguments = _merged(_merged(SETTINGS[protocol], patch), overrides)
        logger.info("%s: %s over %s, %s", PROVIDER_ID, model, protocol, said)
        try:
            if protocol == "chat-completions":
                arguments.setdefault("base_url", self._data.api)
                return neutral_streamer(chat_completions_streamer(api_key=api_key, model=model, **arguments))  # type: ignore[arg-type]  # checked by the streamer
            arguments.setdefault("base_url", ANTHROPIC_BASE_URL)
            return neutral_streamer(anthropic_messages_streamer(api_key=api_key, model=model, **arguments))  # type: ignore[arg-type]  # checked by the streamer
        except (TypeError, ValidationError) as exc:
            raise ZaiCodingPlanError(f"{model} over {protocol}: the streamer refused the arguments: {exc}") from exc


def zai_coding_plan() -> ZaiCodingPlan:
    """Z.ai's GLM Coding Plan: its models over chat-completions or anthropic-messages."""
    return ZaiCodingPlan(_read(models_dev()))


# --- Thinking ------------------------------------------------------------------------------


def _thinking(model: ZaiModel, protocol: Protocol, level: ThinkingLevel | None, settings: JsonObject) -> tuple[JsonObject, str]:
    """The arguments that send `level` for `model` over `protocol`, and what was done, for the log."""
    if level is None:
        return {}, "no thinking settings"
    if not model.reasoning:
        return {}, f"thinking {level}: nothing sent, {model.id} does not reason"
    if protocol == "anthropic-messages":
        if level == "none":
            return {"thinking": {"type": "disabled"}}, "thinking none: off"
        budget = BUDGETS[level]
        max_tokens = settings.get("max_tokens")
        if isinstance(max_tokens, int) and budget >= max_tokens:
            lowered = max_tokens - 1
            return (
                {"thinking": {"type": "enabled", "budget_tokens": lowered}},
                f"thinking {level}: on, budget {lowered} ({budget} lowered below max_tokens {max_tokens})",
            )
        return {"thinking": {"type": "enabled", "budget_tokens": budget}}, f"thinking {level}: on, budget {budget}"
    efforts = _efforts(model)
    if not efforts:
        return {}, f"thinking {level}: nothing sent, {model.id} lists no effort levels"
    if level == "none" and "none" not in efforts:
        lowest = efforts[0]
        return (
            {"reasoning_effort": lowest},
            f"thinking none: reasoning_effort {lowest} ({model.id} can't turn thinking off; used the lowest effort)",
        )
    chosen = _nearest(level, [effort for effort in efforts if effort != "none"] if level != "none" else efforts)
    return {"reasoning_effort": chosen}, f"thinking {level}: reasoning_effort {chosen}"


def _efforts(model: ZaiModel) -> list[ThinkingLevel]:
    listed = {value for option in model.reasoning_options for value in option.values}
    return [level for level in THINKING_LEVELS if level in listed]


def _nearest(level: ThinkingLevel, candidates: list[ThinkingLevel]) -> ThinkingLevel:
    """The candidate closest to `level` on the scale; a tie goes to the higher one."""
    rank = THINKING_LEVELS.index
    return min(candidates, key=lambda value: (abs(rank(value) - rank(level)), -rank(value)))


# --- Helpers -------------------------------------------------------------------------------


def _read(source: ModelsDev) -> ZaiData:
    part = source.query(MODELS_DEV_QUERY)
    found = part.get(PROVIDER_ID) if isinstance(part, dict) else None
    if not isinstance(found, dict) or found.get("models") is None:  # jq gives {api: null, models: null} for none
        raise ZaiCodingPlanError(f"models-dev's copy has no {PROVIDER_ID}: update it with scripts/update_models_dev.py")
    try:
        return ZaiData.model_validate(found)
    except ValidationError as exc:
        raise ZaiCodingPlanError(f"models-dev's {PROVIDER_ID} isn't what this package reads: {exc}") from exc


def _summary(model: ZaiModel) -> ModelSummary:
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


def _did_you_mean(name: str, choices: Mapping[str, object]) -> str:
    close = difflib.get_close_matches(name, list(choices), n=1, cutoff=0.6)
    listed = ", ".join(sorted(choices))
    return f"; did you mean {close[0]!r}? It has {listed}" if close else f"; it has {listed}"

"""Z.ai's GLM Coding Plan as a provider: its models over chat-completions or anthropic-messages.

    zai = zai_coding_plan()
    zai.chat_models()                                       # the plan's models
    model = zai.chat_model("glm-5.4", protocol="chat-completions", api_key=key, thinking="low")

`chat_model()` gives a model (chat-stream's Model) built from the protocol package's parts, with what
this package knows of Z.ai: each endpoint, its client options and request settings, how a thinking
level is sent over each protocol, and where Z.ai departs from the protocol's standard. The
protocol is always the caller's choice; the key comes with each call, so the provider reads no
environment and holds no secret.

`overrides` are request fields, applied last over Z.ai's settings, objects merged key by key; they
can't set the model or the key, which are chat_model()'s own. An override of the thinking field itself
(`reasoning_effort`, `thinking`) replaces what the level would send rather than merging into it.
The endpoints are the provider's own: `zai_coding_plan(base_urls=...)` points a protocol elsewhere
(a proxy, a test server).

Where Z.ai departs from chat-completions: it streams reasoning in `reasoning_content`, a field the
standard doesn't have, and wants it back on the assistant message there (ZAI_CHAT). Over
anthropic-messages it speaks the standard. Reasoning a model produces is tagged with the origin
`zai-coding-plan/<protocol>`, so signed thinking goes back only where it came from.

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
from typing import Annotated, Final

from pydantic import Field, HttpUrl, JsonValue, SecretStr, ValidationError

from otter_anthropic_messages import service as anthropic_messages
from otter_chat_completions import service as chat_completions
from otter_chat_completions.config import ChatDialect
from otter_chat_stream.service import Model
from otter_core.errors import OtterError
from otter_models_dev.service import ModelsDev, models_dev
from otter_zai_coding_plan.config import (
    MODELS_DEV_QUERY,
    PROTOCOLS,
    PROVIDER_ID,
    THINKING_LEVELS,
    ModelSummary,
    Protocol,
    ThinkingLevel,
    ZaiData,
    ZaiModel,
)

__all__ = ["ZAI_CHAT", "ZaiCodingPlan", "ZaiCodingPlanError", "zai_coding_plan"]

logger = logging.getLogger(__name__)

JsonObject = dict[str, JsonValue]

ANTHROPIC_BASE_URL = "https://api.z.ai/api/anthropic"
"""Z.ai's Anthropic-compatible endpoint; models.dev lists only the OpenAI-compatible one."""

TIMEOUT: Final = 120.0
MAX_RETRIES: Final = 2
"""How the SDK client talks to Z.ai, for either protocol: seconds per request, and retries."""

SETTINGS: Final[dict[Protocol, JsonObject]] = {
    "chat-completions": {
        "max_tokens": 4096,
        "stream_options": {"include_usage": True},
        "tool_stream": True,  # stream tool-call arguments as they are generated
    },
    "anthropic-messages": {
        "max_tokens": 4096,
        # Automatic caching of the growing conversation; Z.ai honours only 1h entries (checked live).
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
    },
}
"""Z.ai's request settings for each protocol, sent on every call."""

BUDGETS: Final[dict[ThinkingLevel, int]] = {
    "minimal": 1024,
    "low": 2048,
    "medium": 8192,
    "high": 16384,
    "xhigh": 32768,
    "max": 65536,
}
"""The token budget each level turns thinking on with over anthropic-messages."""

RESERVED = ("api_key", "model", "base_url")


def _read_reasoning(delta: JsonObject) -> str | None:
    text = delta.get("reasoning_content")
    return text if isinstance(text, str) and text else None


def _write_reasoning(text: str) -> JsonObject:
    return {"reasoning_content": text}


ZAI_CHAT: Final = ChatDialect(read_reasoning=_read_reasoning, write_reasoning=_write_reasoning)
"""Where Z.ai departs from chat-completions: reasoning in `reasoning_content`, both ways."""


class ZaiCodingPlanError(OtterError):
    """A model, protocol, thinking level or override the plan can't use."""


class ZaiCodingPlan:
    """The plan's models, made into models. Built by zai_coding_plan."""

    id: Final = PROVIDER_ID

    def __init__(self, data: ZaiData, base_urls: Mapping[Protocol, str]) -> None:
        self._data = data
        self._base_urls = {"chat-completions": data.api, "anthropic-messages": ANTHROPIC_BASE_URL, **base_urls}

    def chat_models(self) -> list[ModelSummary]:
        """The plan's models, by id."""
        return [_summary(self._data.models[model_id]) for model_id in sorted(self._data.models)]

    def chat_model(
        self,
        model: str,
        *,
        protocol: str,
        api_key: SecretStr,
        thinking: ThinkingLevel | None = None,
        overrides: Mapping[str, JsonValue] = {},  # noqa: B006  # only read
    ) -> Model:
        """`model` over `protocol`, at `thinking` (None sends no thinking settings), with `overrides`
        applied last."""
        found = self._data.models.get(model)
        if found is None:
            raise ZaiCodingPlanError(f"{PROVIDER_ID} has no model {model!r}{_did_you_mean(model, self._data.models)}")
        if protocol not in PROTOCOLS:
            raise ZaiCodingPlanError(f"{PROVIDER_ID} speaks {' or '.join(PROTOCOLS)}, not {protocol!r}")
        level: object = thinking
        if level is not None and level not in THINKING_LEVELS:
            raise ZaiCodingPlanError(f"thinking must be one of {', '.join(THINKING_LEVELS)}, not {level!r}")
        if reserved := [name for name in RESERVED if name in overrides]:
            raise ZaiCodingPlanError(
                f"overrides can't set {' or '.join(reserved)}: the model and key are chat_model()'s own arguments, "
                "and the endpoints zai_coding_plan(base_urls=...)'s"
            )

        sent = _merged(SETTINGS[protocol], overrides)  # what will be sent, to fit thinking to it
        patch, said = _thinking(found, protocol, thinking, sent)
        if taken := sorted(patch.keys() & overrides.keys()):  # an override of the field itself replaces it
            patch = {key: value for key, value in patch.items() if key not in taken}
            said = f"{said}, replaced by the overrides' {', '.join(taken)}"
        settings = {"model": model, **_merged(_merged(SETTINGS[protocol], patch), overrides)}
        logger.info("%s: %s over %s, %s", PROVIDER_ID, model, protocol, said)
        origin = f"{PROVIDER_ID}/{protocol}"
        base_url = self._base_urls[protocol]
        try:
            if protocol == "chat-completions":
                return chat_completions.ChatCompletionsModel(
                    chat_completions.Transport(base_url=base_url, api_key=api_key, timeout=TIMEOUT, max_retries=MAX_RETRIES),
                    settings=settings,
                    origin=origin,
                    dialect=ZAI_CHAT,
                )
            return anthropic_messages.AnthropicMessagesModel(
                anthropic_messages.Transport(base_url=base_url, api_key=api_key, timeout=TIMEOUT, max_retries=MAX_RETRIES),
                settings=settings,
                origin=origin,
            )
        except (chat_completions.ChatCompletionsError, anthropic_messages.AnthropicMessagesError) as exc:
            raise ZaiCodingPlanError(f"{model} over {protocol}: {exc}") from exc


def zai_coding_plan(
    base_urls: Annotated[
        dict[Protocol, HttpUrl] | None,
        Field(description="Endpoints in place of Z.ai's, by protocol: a proxy or a test server."),
    ] = None,
) -> ZaiCodingPlan:
    """Z.ai's GLM Coding Plan: its models over chat-completions or anthropic-messages."""
    return ZaiCodingPlan(_read(models_dev()), {protocol: str(url) for protocol, url in (base_urls or {}).items()})


# --- Thinking ------------------------------------------------------------------------------


def _thinking(model: ZaiModel, protocol: Protocol, level: ThinkingLevel | None, settings: JsonObject) -> tuple[JsonObject, str]:
    """The request fields that send `level` for `model` over `protocol`, and what was done, for the log."""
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

"""The package's types: the thinking scale, what it reads from models.dev, and what it lists."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


__all__ = [
    "AUDIO_MODELS",
    "PROTOCOLS",
    "AudioModelSummary",
    "AudioProtocol",
    "Protocol",
    "MODELS_DEV_QUERY",
    "PROVIDER_ID",
    "THINKING_LEVELS",
    "EffortOption",
    "Limit",
    "ModelSummary",
    "OpenAIData",
    "OpenAIModel",
    "ThinkingLevel",
]

PROVIDER_ID = "openai"

Protocol = Literal["chat-completions", "openai-responses"]
PROTOCOLS: tuple[Protocol, ...] = ("chat-completions", "openai-responses")
"""What OpenAI is used over here, named after the protocol packages that implement them."""

MODELS_DEV_QUERY = "{openai: .openai | {models}}"
"""What the package reads from models.dev: OpenAI's models. scripts/update_models_dev.py keeps it in
models-dev's shipped copy."""

ThinkingLevel = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
THINKING_LEVELS: tuple[ThinkingLevel, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
"""The shared scale, lowest first: each level is sent as the nearest effort the model supports."""


class _ModelsDev(BaseModel):
    """models.dev's shape: fields the package doesn't use are ignored, so models.dev can add some."""

    model_config = ConfigDict(extra="ignore", frozen=True)


class EffortOption(_ModelsDev):
    """A model's effort levels. Another kind of option fails validation, so a models.dev change the
    package doesn't handle is caught when the shipped copy is updated, not sent wrong."""

    type: Literal["effort"]
    values: list[ThinkingLevel]


class Limit(_ModelsDev):
    context: int
    output: int


class OpenAIModel(_ModelsDev):
    id: str
    name: str
    type: str | None = Field(default=None, description="What kind of model, if not a chat model: embedding, image, ...")
    status: str | None = Field(default=None, description="deprecated, for a model OpenAI is retiring.")
    reasoning: bool = False
    reasoning_options: list[EffortOption] = []
    tool_call: bool = False
    limit: Limit


class OpenAIData(_ModelsDev):
    models: dict[str, OpenAIModel]


class ModelSummary(BaseModel):
    """One of OpenAI's models, as `models()` lists it."""

    model_config = ConfigDict(frozen=True)

    provider: str = PROVIDER_ID
    id: str
    name: str
    protocols: list[Protocol] = Field(description="The protocols it can be used over; model() takes one.")
    reasoning: bool
    efforts: list[ThinkingLevel] = Field(description="Its effort levels, lowest first; empty if it has none.")
    tool_call: bool
    context: int = Field(description="Context window, in tokens.")
    output: int = Field(description="Most output tokens.")


# --- Voice models ---------------------------------------------------------------------------

AudioProtocol = Literal["openai-realtime", "openai-live"]
"""What OpenAI's voice models speak, one each, named after the protocol packages."""


class AudioModelSummary(BaseModel):
    """One of OpenAI's voice models, as `audio_models()` lists it."""

    model_config = ConfigDict(frozen=True)

    provider: str = PROVIDER_ID
    id: str
    name: str
    protocol: AudioProtocol
    efforts: list[ThinkingLevel] = Field(description="Its effort levels, lowest first; empty if it has none.")


_REALTIME_EFFORTS: list[ThinkingLevel] = ["minimal", "low", "medium", "high", "xhigh"]

AUDIO_MODELS: dict[str, AudioModelSummary] = {
    model.id: model
    for model in (
        AudioModelSummary(id="gpt-live-1.1", name="GPT-Live-1.1", protocol="openai-live", efforts=[]),
        AudioModelSummary(id="gpt-live-1.2", name="GPT-Live-1.2", protocol="openai-live", efforts=[]),
        AudioModelSummary(id="gpt-realtime-1.5", name="GPT-Realtime-1.5", protocol="openai-realtime", efforts=[]),
        AudioModelSummary(id="gpt-realtime-2.1", name="GPT-Realtime-2.1", protocol="openai-realtime", efforts=_REALTIME_EFFORTS),
        AudioModelSummary(
            id="gpt-realtime-2.1-mini", name="GPT-Realtime-2.1 mini", protocol="openai-realtime", efforts=_REALTIME_EFFORTS
        ),
    )
}
"""OpenAI's current voice models. models.dev doesn't list them, so they are kept here by hand, from
OpenAI's own pages (December 2026): the models from https://developers.openai.com/api/docs/models,
the efforts from the Realtime reference's `reasoning.effort`. Transcription and translation models
aren't among them: they don't converse."""

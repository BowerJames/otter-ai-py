"""The package's types: the thinking scale, what it reads from models.dev, and what it lists."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


__all__ = [
    "PROTOCOLS",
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
    """One of OpenAI's models, as `chat_models()` lists it."""

    model_config = ConfigDict(frozen=True)

    provider: str = PROVIDER_ID
    id: str
    name: str
    protocols: list[Protocol] = Field(description="The protocols it can be used over; chat_model() takes one.")
    reasoning: bool
    efforts: list[ThinkingLevel] = Field(description="Its effort levels, lowest first; empty if it has none.")
    tool_call: bool
    context: int = Field(description="Context window, in tokens.")
    output: int = Field(description="Most output tokens.")

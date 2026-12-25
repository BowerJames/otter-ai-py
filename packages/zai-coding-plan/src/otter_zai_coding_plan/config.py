"""The package's types: the thinking scale, what it reads from models.dev, and what it lists."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "MODELS_DEV_QUERY",
    "PROTOCOLS",
    "PROVIDER_ID",
    "THINKING_LEVELS",
    "EffortOption",
    "Limit",
    "ModelSummary",
    "Protocol",
    "ThinkingLevel",
    "ZaiData",
    "ZaiModel",
]

PROVIDER_ID = "zai-coding-plan"

MODELS_DEV_QUERY = '{"zai-coding-plan": .["zai-coding-plan"] | {api, models}}'
"""What the package reads from models.dev: the plan's endpoint and models. scripts/update_models_dev.py
keeps it in models-dev's shipped copy."""

Protocol = Literal["chat-completions", "anthropic-messages"]
PROTOCOLS: tuple[Protocol, ...] = ("chat-completions", "anthropic-messages")
"""What Z.ai speaks, named after the protocol packages that implement them."""

ThinkingLevel = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
THINKING_LEVELS: tuple[ThinkingLevel, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
"""The shared scale, lowest first: each level is sent as the nearest the model and protocol support."""


class _ModelsDev(BaseModel):
    """models.dev's shape: fields the package doesn't use are ignored, so models.dev can add some."""

    model_config = ConfigDict(extra="ignore", frozen=True)


class EffortOption(_ModelsDev):
    """A model's effort levels. Another kind of option fails validation, so a model.dev change the
    package doesn't handle is caught when the shipped copy is updated, not sent wrong."""

    type: Literal["effort"]
    values: list[ThinkingLevel]


class Limit(_ModelsDev):
    context: int
    output: int


class ZaiModel(_ModelsDev):
    id: str
    name: str
    reasoning: bool = False
    reasoning_options: list[EffortOption] = []
    tool_call: bool = False
    limit: Limit


class ZaiData(_ModelsDev):
    api: str
    models: dict[str, ZaiModel]


class ModelSummary(BaseModel):
    """One of the plan's models, as `chat_models()` lists it."""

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

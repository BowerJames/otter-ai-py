"""The package's input contract: what a stream config may contain.

Field names follow the openai SDK. `client` holds the arguments to `AsyncOpenAI(...)` and
`request` the arguments to `client.chat.completions.create(..., stream=True)`. Only the SDK
parameters listed here are supported; anything provider-specific goes in `extra_body`.
Ranges are the SDK's own; a provider may accept less and will reject what it doesn't.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from typing import Literal

from pydantic import Field, HttpUrl, JsonValue

from otter_core.config import BaseConfig, EnvSecret

__all__ = ["ClientConfig", "Message", "RequestConfig", "StreamConfig", "StreamOptions"]

Role = Literal["system", "developer", "user", "assistant"]


class ClientConfig(BaseConfig):
    """How to reach the API: the arguments to `AsyncOpenAI(...)`."""

    base_url: HttpUrl = Field(description="Base URL of the OpenAI-compatible API.")
    api_key: EnvSecret = Field(description="API key, as an environment variable reference like ${ZAI_API_KEY}.")
    timeout: float = Field(default=60, gt=0, description="Request timeout in seconds.")
    max_retries: int = Field(default=2, ge=0, description="Retries on connection errors, 429 and 5xx.")


class Message(BaseConfig):
    """One text message in the conversation."""

    role: Role = Field(description="Who is speaking: system, developer, user or assistant.")
    content: str = Field(min_length=1, description="The message text.")


class StreamOptions(BaseConfig):
    """The SDK's `stream_options`."""

    include_usage: bool = Field(description="Ask the API to report token usage at the end of the stream.")


class RequestConfig(BaseConfig):
    """What to ask for: the arguments to `chat.completions.create(...)`. Unset fields are not sent."""

    model: str = Field(min_length=1, description="The provider's model identifier.")
    messages: list[Message] = Field(min_length=1, description="The conversation so far, oldest first.")
    temperature: float | None = Field(default=None, ge=0, le=2, description="Sampling temperature.")
    top_p: float | None = Field(default=None, ge=0, le=1, description="Nucleus sampling probability mass.")
    max_tokens: int | None = Field(default=None, ge=1, description="Cap on generated tokens (older parameter).")
    max_completion_tokens: int | None = Field(
        default=None, ge=1, description="Cap on generated tokens (newer parameter; providers vary)."
    )
    stop: list[str] | None = Field(
        default=None, min_length=1, max_length=4, description="Sequences that end generation."
    )
    seed: int | None = Field(default=None, description="Seed for best-effort deterministic sampling.")
    stream_options: StreamOptions | None = Field(default=None, description="Streaming options.")
    extra_body: dict[str, JsonValue] = Field(
        default_factory=dict, description="Provider-specific fields, merged into the request body as-is."
    )


class StreamConfig(BaseConfig):
    """Configuration for `otter chat-completions stream`."""

    client: ClientConfig
    request: RequestConfig

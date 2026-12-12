"""The package's input contract: fixed streams, scripted streams, and `otter scripted-model play`.

A fixed stream is one generation: model-stream's events, played back exactly as written whenever
it is called. A scripted stream is a sequence of fixed streams: call n plays the n-th. As
components they live in local/components/scripted-model/fixed-stream/ and .../model/; a scripted
stream's folder is `model/` because that is the role it plays for whoever uses it.

Every model in __all__ has a JSON Schema snapshot in schemas/. After changing a model,
run `uv run otter dev schemas` and commit the regenerated snapshot with the change.
"""

from typing import Annotated, Literal

from pydantic import Field

from otter_core.config import BaseConfig
from otter_model_stream.events import StreamEvent

__all__ = ["FixedStreamConfig", "PlayConfig", "ScriptedStreamConfig"]

AfterLast = Literal["error", "repeat", "cycle"]


class FixedStreamConfig(BaseConfig):
    """One generation, played back exactly as written whenever it is called."""

    events: list[StreamEvent] = Field(
        min_length=1,
        description=(
            "model-stream's events, in the shapes of a run's events.jsonl, played in order. Each is "
            "checked by model-stream's own models and nothing else, so a stream may be deliberately "
            "inconsistent; a well-formed generation ends with `message` and then `finish`."
        ),
    )


class ScriptedStreamConfig(BaseConfig):
    """A sequence of fixed streams: call n plays the n-th. It ignores what it is sent."""

    streams: list[Annotated[str, Field(min_length=1)] | FixedStreamConfig] = Field(
        min_length=1,
        description=(
            "Fixed streams in call order: a name (local/components/scripted-model/fixed-stream/"
            "<name>.yaml) or a path, or one written inline as {events: [...]}."
        ),
    )
    after_last: AfterLast = Field(
        default="error",
        description=(
            "A call after the last fixed stream: error, repeat (the last one again) or cycle "
            "(from the first again)."
        ),
    )


class PlayConfig(BaseConfig):
    """Configuration for `otter scripted-model play`: call a scripted stream and print each call."""

    model: Annotated[str, Field(min_length=1)] | ScriptedStreamConfig = Field(
        description=(
            "The scripted stream: a name (local/components/scripted-model/model/<name>.yaml) or a "
            "path, or one written inline."
        )
    )
    calls: int | None = Field(
        default=None, ge=1, description="How many calls to make; omitted, one per fixed stream."
    )

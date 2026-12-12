"""Fixed streams and scripted streams as models. Async and CLI-free.

A model is a callable: `model(system_message=..., messages=..., tools=...)` streams one turn as
model-stream's events. Both of this package's models ignore what they are sent:

    model = fixed_stream(config)                    # plays the same generation on every call
    model = scripted_stream([first, second, ...])   # call n plays the n-th model
    model = build_scripted_stream(config)           # a ScriptedStreamConfig, its names resolved

`scripted_stream` takes any models, so it can sequence real ones as well as fixed streams. Each
build starts at call 1; the position is the only state, and two builds never share it.
"""

from collections.abc import AsyncGenerator, Sequence
from typing import Protocol

from otter_core.errors import OtterError
from otter_model_stream.config import Message as ConversationMessage
from otter_model_stream.config import Tool
from otter_model_stream.events import StreamEvent
from otter_scripted_model.config import AfterLast, FixedStreamConfig, ScriptedStreamConfig

__all__ = ["Model", "ScriptedModelError", "build_scripted_stream", "fixed_stream", "scripted_stream"]


class Model(Protocol):
    """A model as this package makes and sequences them: streams one turn when called."""

    def __call__(
        self,
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[Tool] = (),
    ) -> AsyncGenerator[StreamEvent]: ...


class ScriptedModelError(OtterError):
    """A scripted stream was called after its last fixed stream (after_last: error), or built
    before its fixed streams were loaded."""


def fixed_stream(config: FixedStreamConfig) -> Model:
    """A model that plays `config.events` in order on every call, whatever it is sent."""

    async def play(
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[Tool] = (),
    ) -> AsyncGenerator[StreamEvent]:
        for event in config.events:
            yield event

    return play


def scripted_stream(models: Sequence[Model], *, after_last: AfterLast = "error") -> Model:
    """A model whose call n is `models[n - 1]`'s. After the last: an error, the last again
    (`repeat`) or the first again (`cycle`). The error comes from the call itself, before any
    event."""
    if not models:
        raise ValueError("a scripted stream needs at least one model")
    script = list(models)
    calls = 0

    def call(
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[Tool] = (),
    ) -> AsyncGenerator[StreamEvent]:
        nonlocal calls
        calls += 1
        if calls <= len(script):
            index = calls - 1
        elif after_last == "repeat":
            index = len(script) - 1
        elif after_last == "cycle":
            index = (calls - 1) % len(script)
        else:
            raise ScriptedModelError(
                f"call {calls} of a scripted stream with {len(script)} fixed "
                f"stream{'s' if len(script) != 1 else ''} (after_last: error)"
            )
        return script[index](system_message=system_message, messages=messages, tools=tools)

    return call


def build_scripted_stream(config: ScriptedStreamConfig) -> Model:
    """The scripted stream `config` describes. Its fixed streams must be loaded already: names
    are resolved in cli.py, so the run record holds the events played."""
    streams: list[Model] = []
    for position, stream in enumerate(config.streams):
        if isinstance(stream, str):
            raise ScriptedModelError(f"streams[{position}] {stream!r} is a name; load the fixed stream it names first")
        streams.append(fixed_stream(stream))
    return scripted_stream(streams, after_last=config.after_last)

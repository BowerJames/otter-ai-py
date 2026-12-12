"""Fixed streams and scripted streams: models for repeatable examples. Async and CLI-free.

A model is a callable: `model(system_message=..., messages=..., tools=...)` streams one turn as
model-stream's events. Both of this package's models ignore what they are sent:

    model = fixed_stream(events)                     # plays the same generation on every call
    model = scripted_stream([first, second, ...])    # call n plays the n-th model

As components:

    component: scripted-model:fixed_stream
    config:
      events: [...]                                  # model-stream's events, played exactly

    component: scripted-model:scripted_stream
    config:
      streams: [!component a:b:give-up, ...]         # any models, by reference or inline
      after_last: error                              # error | repeat | cycle

`scripted_stream` takes any models, so it can sequence real ones as well as fixed streams. Each
build starts at call 1; the position is the only state, and two builds never share it.
"""

from collections.abc import AsyncGenerator, Sequence
from typing import Annotated, Protocol

from pydantic import Field

from otter_core.components import Built, factory
from otter_core.errors import OtterError
from otter_model_stream.config import Message as ConversationMessage
from otter_model_stream.config import Tool
from otter_model_stream.events import StreamEvent
from otter_scripted_model.config import AfterLast

__all__ = ["Model", "ScriptedModelError", "fixed_stream", "scripted_stream"]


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
    """A scripted stream was called after its last stream (after_last: error)."""


@factory
def fixed_stream(
    events: Annotated[
        list[StreamEvent],
        Field(
            min_length=1,
            description=(
                "model-stream's events, in the shapes of a run file's items, played in order. Each is "
                "checked by model-stream's own models and nothing else, so a stream may be deliberately "
                "inconsistent; a well-formed generation ends with `message` and then `finish`."
            ),
        ),
    ],
) -> Model:
    """One generation: a model that plays `events` in order on every call, whatever it is sent."""
    played = list(events)

    async def play(
        *,
        system_message: str | None,
        messages: Sequence[ConversationMessage],
        tools: Sequence[Tool] = (),
    ) -> AsyncGenerator[StreamEvent]:
        for event in played:
            yield event

    return play


@factory
def scripted_stream(
    streams: Annotated[
        list[Built[Model]],
        Field(min_length=1, description="The models in call order, usually fixed streams: call n plays the n-th."),
    ],
    after_last: Annotated[
        AfterLast,
        Field(description="A call after the last: error, repeat (the last again) or cycle (from the first again)."),
    ] = "error",
) -> Model:
    """A sequence of models: call n is `streams[n - 1]`'s. After the last, an error, the last again
    (`repeat`) or the first again (`cycle`). The error comes from the call itself, before any event."""
    if not streams:
        raise ValueError("a scripted stream needs at least one model")
    script = list(streams)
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
                f"call {calls} of a scripted stream with {len(script)} "
                f"stream{'s' if len(script) != 1 else ''} (after_last: error)"
            )
        return script[index](system_message=system_message, messages=messages, tools=tools)

    return call

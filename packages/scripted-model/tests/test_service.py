from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing

import pytest

from otter_model_stream.config import Message as ConversationMessage
from otter_model_stream.config import Tool, UserMessage
from otter_model_stream.events import (
    Finish,
    Message,
    ReplyMessage,
    ReplyText,
    StreamEvent,
    TextDelta,
    ToolCall,
)
from otter_scripted_model.config import AfterLast
from otter_scripted_model.service import Model, ScriptedModelError, fixed_streamer, scripted_streamer


def says(text: str) -> list[StreamEvent]:
    return [
        TextDelta(text=text),
        Message(message=ReplyMessage(content=[ReplyText(text=text)])),
        Finish(reason="stop", provider_reason="stop"),
    ]


async def play(model: Model, messages: Sequence[ConversationMessage] = (), tools: Sequence[Tool] = ()) -> list[StreamEvent]:
    async with aclosing(model(system_message=None, messages=messages, tools=tools)) as events:
        return [event async for event in events]


async def texts(model: Model, calls: int) -> list[str]:
    played = []
    for _ in range(calls):
        played.append("".join(e.text for e in await play(model) if isinstance(e, TextDelta)))
    return played


async def test_a_fixed_stream_plays_its_events_exactly_on_every_call() -> None:
    events = says("hi")
    model = fixed_streamer(events)
    assert await play(model) == events
    asked = [UserMessage(role="user", content="something else entirely")]
    assert await play(model, asked, [Tool(name="t")]) == events  # whatever it is sent


async def test_a_fixed_stream_may_be_inconsistent() -> None:
    """Only each event is checked: no message, a tool call it never finishes. The consumer decides."""
    events: list[StreamEvent] = [ToolCall(id="c", name="x", arguments="{"), TextDelta(text="cut")]
    assert [type(e) for e in await play(fixed_streamer(events))] == [ToolCall, TextDelta]


async def test_a_scripted_stream_plays_call_n_from_stream_n() -> None:
    model = scripted_streamer([fixed_streamer(says("one")), fixed_streamer(says("two"))])
    assert await texts(model, 2) == ["one", "two"]
    with pytest.raises(ScriptedModelError, match=r"call 3 of a scripted stream with 2 streams \(after_last: error\)"):
        model(system_message=None, messages=[])  # the call itself fails, before any event


@pytest.mark.parametrize(
    ("after_last", "expected"),
    [("repeat", ["one", "two", "two", "two"]), ("cycle", ["one", "two", "one", "two"])],
)
async def test_after_the_last_stream(after_last: AfterLast, expected: list[str]) -> None:
    streams = [fixed_streamer(says("one")), fixed_streamer(says("two"))]
    assert await texts(scripted_streamer(streams, after_last=after_last), 4) == expected


async def test_each_build_starts_at_the_first_call() -> None:
    first = scripted_streamer([fixed_streamer(says("one")), fixed_streamer(says("two"))])
    second = scripted_streamer([fixed_streamer(says("one")), fixed_streamer(says("two"))])
    assert await texts(first, 1) == ["one"]
    assert await texts(second, 2) == ["one", "two"]


async def test_a_scripted_stream_sequences_any_models() -> None:
    seen: list[int] = []

    async def counting(
        *, system_message: str | None, messages: Sequence[ConversationMessage], tools: Sequence[Tool] = ()
    ) -> AsyncGenerator[StreamEvent]:
        seen.append(len(messages))
        for event in says("live"):
            yield event

    model = scripted_streamer([fixed_streamer(says("scripted")), counting])
    assert await texts(model, 2) == ["scripted", "live"]
    assert seen == [0]

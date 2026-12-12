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
from otter_scripted_model.config import FixedStreamConfig, ScriptedStreamConfig
from otter_scripted_model.service import (
    Model,
    ScriptedModelError,
    build_scripted_stream,
    fixed_stream,
    scripted_stream,
)


def says(text: str) -> FixedStreamConfig:
    return FixedStreamConfig(
        events=[
            TextDelta(text=text),
            Message(message=ReplyMessage(content=[ReplyText(text=text)])),
            Finish(reason="stop", provider_reason="stop"),
        ]
    )


async def play(model: Model, messages: Sequence[ConversationMessage] = (), tools: Sequence[Tool] = ()) -> list[StreamEvent]:
    async with aclosing(model(system_message=None, messages=messages, tools=tools)) as events:
        return [event async for event in events]


async def texts(model: Model, calls: int) -> list[str]:
    played = []
    for _ in range(calls):
        played.append("".join(e.text for e in await play(model) if isinstance(e, TextDelta)))
    return played


async def test_a_fixed_stream_plays_its_events_exactly_on_every_call() -> None:
    config = says("hi")
    model = fixed_stream(config)
    assert await play(model) == config.events
    asked = [UserMessage(role="user", content="something else entirely")]
    assert await play(model, asked, [Tool(name="t")]) == config.events  # whatever it is sent


async def test_a_fixed_stream_may_be_inconsistent() -> None:
    """Only each event is checked: no message, a tool call it never finishes. The consumer decides."""
    config = FixedStreamConfig.model_validate(
        {"events": [{"type": "tool_call", "id": "c", "name": "x", "arguments": "{"}, {"type": "text", "text": "cut"}]}
    )
    assert [type(e) for e in await play(fixed_stream(config))] == [ToolCall, TextDelta]


async def test_a_scripted_stream_plays_call_n_from_stream_n() -> None:
    model = scripted_stream([fixed_stream(says("one")), fixed_stream(says("two"))])
    assert await texts(model, 2) == ["one", "two"]
    with pytest.raises(ScriptedModelError, match=r"call 3 of a scripted stream with 2 fixed streams \(after_last: error\)"):
        model(system_message=None, messages=[])  # the call itself fails, before any event


@pytest.mark.parametrize(
    ("after_last", "expected"),
    [("repeat", ["one", "two", "two", "two"]), ("cycle", ["one", "two", "one", "two"])],
)
async def test_after_the_last_stream(after_last: str, expected: list[str]) -> None:
    config = ScriptedStreamConfig.model_validate({"streams": [says("one"), says("two")], "after_last": after_last})
    assert await texts(build_scripted_stream(config), 4) == expected


async def test_each_build_starts_at_the_first_call() -> None:
    config = ScriptedStreamConfig(streams=[says("one"), says("two")])
    first, second = build_scripted_stream(config), build_scripted_stream(config)
    assert await texts(first, 1) == ["one"]
    assert await texts(second, 2) == ["one", "two"]


async def test_a_scripted_stream_sequences_any_models() -> None:
    seen: list[int] = []

    async def counting(
        *, system_message: str | None, messages: Sequence[ConversationMessage], tools: Sequence[Tool] = ()
    ) -> AsyncGenerator[StreamEvent]:
        seen.append(len(messages))
        for event in says("live").events:
            yield event

    model = scripted_stream([fixed_stream(says("scripted")), counting])
    assert await texts(model, 2) == ["scripted", "live"]
    assert seen == [0]


def test_names_must_be_loaded_before_building() -> None:
    with pytest.raises(ScriptedModelError, match=r"streams\[1\] 'later' is a name; load the fixed stream it names first"):
        build_scripted_stream(ScriptedStreamConfig(streams=[says("one"), "later"]))


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"events": []}, "at least 1 item"),
        ({"events": [{"type": "text"}]}, "text"),
        ({"events": [{"type": "speech", "text": "x"}]}, "speech"),
    ],
)
def test_fixed_stream_rules(data: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        FixedStreamConfig.model_validate(data)


@pytest.mark.parametrize(
    "data",
    [{"streams": []}, {"streams": ["a"], "after_last": "stop"}, {"streams": [""]}],
)
def test_scripted_stream_rules(data: object) -> None:
    with pytest.raises(ValueError):
        ScriptedStreamConfig.model_validate(data)

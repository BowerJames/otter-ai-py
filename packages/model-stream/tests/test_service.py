"""The neutral turn every protocol package builds: deltas as they come, then the whole turn."""

import pytest

from otter_model_stream.conversation import AssistantMessage, ReasoningBlock, TextBlock
from otter_model_stream.events import AssistantMessageEvent, ReasoningDelta, TextDelta, ToolCallDelta, Usage
from otter_model_stream.service import ModelStreamError, Turn
from otter_tools.conversation import ToolCallBlock


def test_deltas_are_returned_as_they_come_and_nothing_for_nothing() -> None:
    turn = Turn("p/x")
    assert turn.reasoning(0, "Think") == ReasoningDelta(text="Think")
    assert turn.text(1, "Hi") == TextDelta(text="Hi")
    assert turn.text(1, "") is None
    assert turn.reasoning(0, "") is None
    assert turn.call(2, id="c1", name="add") == ToolCallDelta(index=0, id="c1", name="add")
    assert turn.call(2, arguments='{"a": 1}') == ToolCallDelta(index=0, arguments='{"a": 1}')
    assert turn.call(2) is None


def test_the_message_follows_the_positions_and_tags_reasoning_with_the_origin() -> None:
    turn = Turn("some-provider/anthropic-messages")
    turn.text(3, "Done.")
    turn.call(5, id="c1", name="add", arguments='{"a"')
    turn.call(5, arguments=": 1}")
    turn.reasoning(1, "Sum it.")
    turn.draft(1, "reasoning").signature = "sig"
    assert turn.message() == AssistantMessage(
        role="assistant",
        content=[
            ReasoningBlock(type="reasoning", text="Sum it.", origin="some-provider/anthropic-messages", signature="sig"),
            TextBlock(type="text", text="Done."),
            ToolCallBlock(type="tool_call", id="c1", name="add", arguments='{"a": 1}'),
        ],
    )


def test_calls_are_numbered_in_the_order_they_began() -> None:
    turn = Turn("p/x")
    first = turn.call(7, id="a", name="f")
    second = turn.call(2, id="b", name="g")
    assert first is not None and second is not None
    assert (first.index, second.index, turn.calls()) == (0, 1, 2)


def test_parsed_arguments_replace_the_text() -> None:
    turn = Turn("p/x")
    turn.call(0, id="c1", name="add", arguments='{"a": 1}')
    turn.draft(0, "tool_call").arguments = {"a": 1}
    message = turn.message()
    assert message is not None and message.tool_calls()[0].arguments == {"a": 1}


def test_empty_text_says_nothing_and_an_empty_turn_has_no_message() -> None:
    turn = Turn("p/x")
    turn.draft(0, "text")
    assert turn.event(reason="stop", provider_reason="end_turn", usage=None) == AssistantMessageEvent(
        message=None, reason="stop", provider_reason="end_turn"
    )


def test_reasoning_with_only_opaque_parts_is_kept() -> None:
    turn = Turn("openai/openai-responses")
    draft = turn.draft(0, "reasoning")
    draft.id, draft.encrypted = "rs_1", "enc"
    message = turn.message()
    assert message is not None
    assert message.blocks() == [
        ReasoningBlock(type="reasoning", text="", origin="openai/openai-responses", id="rs_1", encrypted="enc")
    ]


@pytest.mark.parametrize(("id", "name", "missing"), [(None, "add", "an id"), ("c1", None, "a name")])
def test_a_call_without_an_id_or_name_is_an_error(id: str | None, name: str | None, missing: str) -> None:
    turn = Turn("p/x")
    turn.call(0, id=id, name=name, arguments="{}")
    with pytest.raises(ModelStreamError, match=f"tool call 0 arrived without {missing}"):
        turn.message()


def test_the_event_carries_why_it_ended_and_its_usage() -> None:
    turn = Turn("p/x")
    turn.text(0, "Hi.")
    usage = Usage(input_tokens=5, output_tokens=2)
    event = turn.event(reason="stop", provider_reason="stop", usage=usage)
    assert event.message == AssistantMessage(role="assistant", content=[TextBlock(type="text", text="Hi.")])
    assert (event.reason, event.provider_reason, event.usage) == ("stop", "stop", usage)

from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from otter_model_stream.config import check_conversation
from otter_model_stream.conversation import AssistantMessage, Message, ReasoningBlock
from otter_tools.config import Tool

CALL = {"type": "tool_call", "id": "c1", "name": "get_weather", "arguments": {"city": "Paris"}}
MESSAGES = TypeAdapter(list[Message])


def check(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> None:
    check_conversation(MESSAGES.validate_python(messages), [Tool.model_validate(tool) for tool in tools or []])


@pytest.mark.parametrize(
    ("messages", "tools", "message"),
    [
        ([{"role": "user", "content": "q"}], [{"name": "a"}, {"name": "a"}], "tool names must be unique; repeated: a"),
        (
            [{"role": "user", "content": "q"}, {"role": "tool", "tool_call_id": "x", "content": "r"}],
            [],
            "does not answer a tool call",
        ),
        (
            [{"role": "user", "content": "q"}, {"role": "assistant", "content": [CALL]}, {"role": "user", "content": "again"}],
            [],
            "no tool message for tool call 'c1'",
        ),
        (
            [{"role": "assistant", "content": [CALL]}, {"role": "tool", "tool_call_id": "c1", "content": "r"},
             {"role": "assistant", "content": [CALL]}],
            [],
            "tool call id 'c1' is used twice",
        ),
    ],
)
def test_invalid_conversations_are_rejected(messages: list[dict[str, Any]], tools: list[dict[str, Any]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check(messages, tools)


def test_an_unanswered_call_in_the_last_message_is_allowed() -> None:
    check([{"role": "user", "content": "q"}, {"role": "assistant", "content": [CALL]}])


@pytest.mark.parametrize("opaque", [{"signature": "s"}, {"id": "rs_1"}, {"encrypted": "e"}])
def test_opaque_reasoning_must_name_its_origin(opaque: dict[str, str]) -> None:
    with pytest.raises(ValidationError, match="must say where it came from"):
        AssistantMessage.model_validate({"role": "assistant", "content": [{"type": "reasoning", "text": "t", **opaque}]})


def test_plain_reasoning_needs_no_origin() -> None:
    message = AssistantMessage.model_validate({"role": "assistant", "content": [{"type": "reasoning", "text": "t"}]})
    [block] = message.blocks()
    assert isinstance(block, ReasoningBlock) and not block.opaque()

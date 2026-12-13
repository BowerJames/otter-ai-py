from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError, validate_call

from otter_anthropic_messages.config import AssistantMessage, Message, RequestSettings, Tool, UserMessage
from otter_anthropic_messages.service import anthropic_messages_streamer

CONVERSATION = TypeAdapter(list[Message])

CALL = {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Paris"}}
RESULT = {"type": "tool_result", "tool_use_id": "call_1", "content": "14 °C"}
WEATHER = {"name": "get_weather", "input_schema": {"type": "object"}}
FIVE = {"type": "ephemeral"}
HOUR = {"type": "ephemeral", "ttl": "1h"}


def settings(**fields: Any) -> RequestSettings:
    return RequestSettings.model_validate({"model": "m", "max_tokens": 4096, **fields})


def test_minimal_settings_leave_the_rest_unset() -> None:
    minimal = settings()
    assert (minimal.tool_choice, minimal.thinking, minimal.cache_control, minimal.stop_sequences) == (None,) * 4
    assert minimal.extra_body == {}


def test_a_conversation_with_tool_calls_and_thinking() -> None:
    messages = CONVERSATION.validate_python([
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "", "signature": "sig"}, CALL]},
        {"role": "user", "content": [{**RESULT, "is_error": True}, {"type": "text", "text": "and now?"}]},
        {"role": "assistant", "content": "Prefilled start"},
    ])
    assistant = messages[1]
    assert isinstance(assistant, AssistantMessage)
    assert not isinstance(assistant.content, str)
    assert [block.type for block in assistant.content] == ["thinking", "tool_use"]


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"temperature": 0.5}, "Extra inputs are not permitted"),
        ({"thinking": {"type": "enabled", "budget_tokens": 512}}, "greater than or equal to 1024"),
        ({"max_tokens": 2048, "thinking": {"type": "enabled", "budget_tokens": 2048}},
         "budget_tokens must be less than max_tokens"),
        ({"thinking": {"type": "sometimes"}}, "does not match any of the expected tags"),
    ],
)
def test_invalid_settings_are_rejected(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        settings(**fields)


@pytest.mark.parametrize(
    "message",
    [
        {"role": "system", "content": "x"},
        {"role": "user", "content": [{"type": "thinking", "thinking": "x", "signature": "s"}]},
        {"role": "user", "content": [{"type": "image", "source": {}}]},
    ],
)
def test_messages_of_other_shapes_are_rejected(message: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="does not match any of the expected tags"):
        CONVERSATION.validate_python([message])


@pytest.mark.parametrize(
    ("arguments", "field"),
    [
        ({"base_url": "not a url"}, "base_url"),
        ({"timeout": 0}, "timeout"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"thinking": {"type": "enabled", "budget_tokens": 512}}, "budget_tokens"),
    ],
)
def test_the_factory_checks_its_arguments(arguments: dict[str, Any], field: str) -> None:
    """What otter-dev checks a component's config against: the factory's own signature."""
    given = {"base_url": "https://llm.test", "api_key": "sk-test", "model": "m", "max_tokens": 4096, **arguments}
    with pytest.raises(ValidationError, match=field):
        validate_call(anthropic_messages_streamer)(**given)


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "user", "content": []}],
        [{"role": "user", "content": ""}],
        [{"role": "user", "content": [RESULT]}],
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": [CALL]},
         {"role": "user", "content": [{"type": "text", "text": "x"}, RESULT]}],
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": [CALL]},
         {"role": "user", "content": "no results"}],
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": [CALL]},
         {"role": "assistant", "content": "again"}],
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": [CALL]},
         {"role": "user", "content": [RESULT]}, {"role": "assistant", "content": [CALL]}],
    ],
)
def test_conversations_are_checked_for_shape_only(messages: list[dict[str, Any]]) -> None:
    # the API refuses what it refuses, with its own message; the shapes take it as given
    CONVERSATION.validate_python(messages)


def test_tools_and_tool_choice_are_checked_for_shape_only() -> None:
    tools = [Tool.model_validate(tool) for tool in (WEATHER, WEATHER, {**WEATHER, "name": "bad name"})]
    assert [tool.name for tool in tools] == ["get_weather", "get_weather", "bad name"]
    assert settings(tool_choice={"type": "tool", "name": "other"}).tool_choice is not None


# --- prompt-cache breakpoints ----------------------------------------------------------------


def test_cache_breakpoints_validate_wherever_a_block_takes_one() -> None:
    tool = Tool.model_validate({**WEATHER, "cache_control": HOUR})
    message = UserMessage.model_validate({"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": FIVE}]})
    assert tool.cache_control is not None and tool.cache_control.ttl == "1h"
    assert not isinstance(message.content, str) and message.content[0].cache_control is not None
    assert settings(cache_control=HOUR).cache_control is not None


def test_breakpoints_the_api_may_refuse_still_validate() -> None:
    # more than four, or a 1h one after a 5m one: the API's call, not ours
    blocks = [{"type": "text", "text": f"part {n}", "cache_control": FIVE if n % 2 else HOUR} for n in range(6)]
    UserMessage.model_validate({"role": "user", "content": blocks})

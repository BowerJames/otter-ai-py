from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError, validate_call

from otter_chat_completions.config import AssistantMessage, Message, RequestSettings, Tool, ToolMessage
from otter_chat_completions.service import chat_completions_streamer

CONVERSATION = TypeAdapter(list[Message])

WEATHER_TOOL: dict[str, Any] = {
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
}
TOOL_CONVERSATION: list[dict[str, Any]] = [
    {"role": "user", "content": "Weather in Paris?"},
    {"role": "assistant", "tool_calls": [{"id": "call_1", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "14°C, light rain"},
]


def test_settings_defaults_leave_everything_unset() -> None:
    settings = RequestSettings(model="test-model")
    assert (settings.temperature, settings.top_p, settings.max_tokens, settings.max_completion_tokens) == (
        None,
        None,
        None,
        None,
    )
    assert (settings.stop, settings.seed, settings.stream_options, settings.reasoning_effort) == (None, None, None, None)
    assert settings.extra_body == {}


def test_extra_body_accepts_nested_json() -> None:
    extra: dict[str, Any] = {"thinking": {"type": "enabled"}, "tags": ["a", 1, True, None]}
    assert RequestSettings(model="m", extra_body=extra).extra_body == extra


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature", 3),
        ("stop", ["a", "b", "c", "d", "e"]),
        ("max_tokens", 0),
        ("n", 2),
        ("tool_choice", "sometimes"),
        ("reasoning_effort", "extreme"),
        ("reasoning_effort", 3),
    ],
)
def test_invalid_settings_are_rejected(field: str, value: Any) -> None:
    with pytest.raises(ValidationError, match=field):
        RequestSettings.model_validate({"model": "m", field: value})


@pytest.mark.parametrize(
    ("arguments", "field"),
    [
        ({"base_url": "not a url"}, "base_url"),
        ({"timeout": 0}, "timeout"),
        ({"max_retries": -1}, "max_retries"),
        ({"model": ""}, "model"),
    ],
)
def test_the_factory_checks_its_arguments(arguments: dict[str, Any], field: str) -> None:
    """What otter-dev checks a component's config against: the factory's own signature."""
    given = {"base_url": "https://llm.test/v1", "api_key": "sk-test", "model": "m", **arguments}
    with pytest.raises(ValidationError, match=field):
        validate_call(chat_completions_streamer)(**given)


def test_an_unknown_role_is_rejected() -> None:
    with pytest.raises(ValidationError, match="bot"):
        CONVERSATION.validate_python([{"role": "bot", "content": "hi"}])


def test_empty_messages_and_empty_content_validate() -> None:
    # only the SDK or the API refuses a conversation; the shapes take it as given
    assert CONVERSATION.validate_python([]) == []
    assert CONVERSATION.validate_python([{"role": "user", "content": ""}])[0].content == ""


def test_a_tool_conversation_validates() -> None:
    assistant, tool = CONVERSATION.validate_python(TOOL_CONVERSATION)[1:]
    assert isinstance(assistant, AssistantMessage)
    assert assistant.content is None
    assert assistant.tool_calls is not None
    assert assistant.tool_calls[0].type == "function"
    assert assistant.tool_calls[0].function.arguments == {"city": "Paris"}
    assert isinstance(tool, ToolMessage)
    definition = Tool.model_validate(WEATHER_TOOL)
    assert definition.type == "function"
    assert definition.function.description is None


@pytest.mark.parametrize(
    ("message", "field"),
    [
        ({"role": "assistant", "tool_calls": [], "x": 1}, "x"),
        ({"role": "tool", "tool_call_id": "call_1"}, "content"),
        ({"role": "assistant", "tool_calls": [{"id": "c", "type": "custom", "function": {"name": "f"}}]}, "type"),
    ],
)
def test_invalid_messages_are_rejected(message: dict[str, Any], field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        CONVERSATION.validate_python([message])


@pytest.mark.parametrize(
    "addition",
    [
        [{"role": "assistant"}],  # neither content nor tool calls
        [{"role": "tool", "tool_call_id": "call_1", "content": "early"}],  # answers no earlier call
        [{"role": "assistant", "tool_calls": [{"id": "call_1", "function": {"name": "f"}}] * 2}],  # same id twice
        [{"role": "assistant", "reasoning_content": "", "content": ""}],  # empty text
    ],
)
def test_conversations_the_api_may_refuse_still_validate(addition: list[dict[str, Any]]) -> None:
    CONVERSATION.validate_python([{"role": "user", "content": "hi"}, *addition])


def test_tools_the_api_may_refuse_still_validate() -> None:
    tools = [Tool.model_validate({"function": {"name": "get weather"}}) for _ in range(2)]
    assert [tool.function.name for tool in tools] == ["get weather", "get weather"]


def test_reasoning_fields_validate() -> None:
    assistant = AssistantMessage.model_validate(
        {
            "role": "assistant",
            "reasoning_content": "Need Paris weather.",
            "tool_calls": [{"id": "call_1", "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}],
        }
    )
    assert assistant.reasoning_content == "Need Paris weather."
    assert assistant.tool_calls is not None
    assert assistant.tool_calls[0].function.arguments == '{"city":"Paris"}'
    assert RequestSettings(model="m", reasoning_effort="max").reasoning_effort == "max"

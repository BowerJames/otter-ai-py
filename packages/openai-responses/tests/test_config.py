from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from otter_openai_responses.config import FunctionCall, InputItem, Message, Reasoning, RequestSettings, Tool

ITEMS = TypeAdapter(list[InputItem])


def test_input_items_are_told_apart_by_type() -> None:
    items = ITEMS.validate_python(
        [
            {"role": "user", "content": "hi"},
            {"type": "reasoning", "id": "rs_1", "encrypted_content": "enc"},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": {"a": 1}},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
        ]
    )
    assert [type(item).__name__ for item in items] == ["Message", "Reasoning", "FunctionCall", "FunctionCallOutput"]
    assert items[0] == Message(role="user", content="hi")


@pytest.mark.parametrize(
    "item",
    [
        {"type": "reasoning", "summary": ["no id"]},
        {"type": "function_call", "name": "f"},
        {"type": "message", "role": "system", "content": "the instructions are the system message"},
        {"type": "message", "role": "user", "content": "hi", "extra": 1},
        {"type": "web_search_call", "id": "ws_1"},
    ],
)
def test_items_that_dont_fit_are_refused(item: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ITEMS.validate_python([item])


def test_defaults() -> None:
    assert Reasoning(id="rs_1") == Reasoning(id="rs_1", summary=[], encrypted_content=None)
    assert FunctionCall(call_id="c1", name="f").arguments == {}
    assert Tool(name="f") == Tool(type="function", name="f", description=None, parameters=None, strict=None)
    settings = RequestSettings(model="m")
    assert settings.model_dump(exclude={"model", "extra_body"}, exclude_none=True) == {}
    assert settings.extra_body == {}


@pytest.mark.parametrize(
    "settings",
    [{"model": ""}, {"model": "m", "max_output_tokens": 0}, {"model": "m", "reasoning_effort": "lots"},
     {"model": "m", "reasoning_summary": "brief"}, {"model": "m", "temperature": 3}],
)
def test_settings_that_dont_fit_are_refused(settings: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RequestSettings.model_validate(settings)

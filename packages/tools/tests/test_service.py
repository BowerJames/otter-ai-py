import json

import pytest
from pydantic import JsonValue

from otter_agent_loop.interfaces import Tool, ToolOutput
from otter_tools.service import CelTool, CelToolError, cel_tool

ADD_PARAMETERS: dict[str, JsonValue] = {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
    "required": ["a", "b"],
}


def add() -> CelTool:
    return cel_tool(name="add", description="Add two numbers together.", parameters=ADD_PARAMETERS, cel="args.a + args.b")


async def test_evaluates_the_expression_over_the_arguments() -> None:
    assert await add()({"a": 5, "b": 6}) == ToolOutput(output="11")


async def test_takes_the_arguments_as_json_text_too() -> None:
    assert await add()('{"a": 5, "b": 6}') == ToolOutput(output="11")


async def test_a_string_is_the_output_as_it_is_and_anything_else_is_json() -> None:
    greet = cel_tool(name="greet", cel="'Hello, ' + args.name")
    assert await greet({"name": "otter"}) == ToolOutput(output="Hello, otter")
    summary = cel_tool(name="summary", cel="{'sum': args.a + args.b, 'both': [args.a, args.b]}")
    output = await summary({"a": 1, "b": 2})
    assert json.loads(output.output) == {"sum": 3, "both": [1, 2]}


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"a": 5}, 'Key not found in map : "b"'),
        ({"a": 5, "b": 6.5}, "No matching overloads found"),
        ("{not json", "the arguments are not valid JSON"),
        ("[1, 2]", "the arguments must be a JSON object"),
    ],
)
async def test_failures_are_error_outputs_with_the_reason(arguments: dict[str, JsonValue] | str, message: str) -> None:
    output = await add()(arguments)
    assert output.is_error
    assert message in output.output


def test_the_definition_is_what_the_model_sees() -> None:
    definition = add().definition
    assert (definition.name, definition.description) == ("add", "Add two numbers together.")
    assert definition.parameters == ADD_PARAMETERS


def test_an_expression_that_does_not_compile_fails_the_build() -> None:
    with pytest.raises(CelToolError, match="tool 'add': the CEL expression doesn't compile"):
        cel_tool(name="add", cel="args.a +")


def test_a_cel_tool_is_an_agent_loop_tool() -> None:
    tool: Tool = add()  # checked by mypy: matches agent-loop's Tool protocol
    assert tool.definition.name == "add"

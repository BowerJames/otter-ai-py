import io
import json
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, Field, JsonValue

from otter_agent_loop.interfaces import Tool, ToolOutput
from otter_tools.config import Toolset
from otter_tools.events import CallResult
from otter_tools.render import render_call
from otter_tools.service import ToolError, ToolsError, build_toolset, call, tool


class Greeter(Toolset):
    greeting: str = "Hello"


@tool
async def greet(
    name: Annotated[str, Field(description="Who to greet.")],
    times: Annotated[int, Field(ge=1, le=3)] = 1,
    *,
    ctx: Greeter,
) -> str:
    """Greet someone."""
    return " ".join([f"{ctx.greeting}, {name}!"] * times)


@tool
async def divide(a: float, b: float) -> str | ToolOutput:
    """Divide a by b."""
    if b == 0:
        raise ToolError("cannot divide by zero", details={"a": a})
    if a < 0:
        return ToolOutput(output="negative", is_error=True)
    return ToolOutput(output=str(a / b), details={"exact": a % b == 0})


@tool
async def pick(colour: Literal["red", "green"]) -> str:
    """Pick a colour."""
    return colour


def test_the_definition_comes_from_the_signature() -> None:
    definition = greet.definition
    assert (definition.name, definition.description) == ("greet", "Greet someone.")
    assert definition.parameters == {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string", "description": "Who to greet."},
            "times": {"type": "integer", "minimum": 1, "maximum": 3, "default": 1},
        },
        "required": ["name"],
    }
    assert pick.definition.parameters is not None
    assert pick.definition.parameters["properties"] == {"colour": {"type": "string", "enum": ["red", "green"]}}


async def test_a_bound_tool_is_an_agent_loop_tool_with_its_context() -> None:
    bound: Tool = greet.bind(Greeter(greeting="Hi"))
    assert bound.definition is greet.definition
    assert await bound({"name": "Ada", "times": 2}) == ToolOutput(output="Hi, Ada! Hi, Ada!")
    assert await bound('{"name": "Ada"}') == ToolOutput(output="Hi, Ada!")


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({}, "invalid arguments: name: Field required"),
        ({"name": "Ada", "times": 9}, "invalid arguments: times: Input should be less than or equal to 3"),
        ({"name": "Ada", "loud": True}, "invalid arguments: loud: Extra inputs are not permitted"),
        ("{oops", "invalid arguments: not valid JSON"),
        ("[1]", "invalid arguments: must be a JSON object"),
    ],
)
async def test_bad_arguments_go_back_to_the_model(arguments: dict[str, JsonValue] | str, message: str) -> None:
    output = await greet.bind(Greeter())(arguments)
    assert output.is_error and output.output.startswith(message)


async def test_failures_are_error_outputs_and_details_are_kept() -> None:
    bound = divide.bind()
    assert await bound({"a": 1, "b": 0}) == ToolOutput(output="cannot divide by zero", is_error=True, details={"a": 1.0})
    assert await bound({"a": -1, "b": 2}) == ToolOutput(output="negative", is_error=True)
    assert await bound({"a": 4, "b": 2}) == ToolOutput(output="2.0", details={"exact": True})


async def test_bugs_propagate() -> None:
    @tool
    async def broken() -> str:
        """Always fails."""
        raise KeyError("bug")

    with pytest.raises(KeyError):
        await broken.bind()({})


def test_tools_must_be_describable() -> None:
    async def undocumented() -> str:
        return ""

    with pytest.raises(TypeError, match="needs a docstring"):
        tool(undocumented)

    async def two_contexts(*, a: Greeter, b: Greeter) -> str:
        """Two contexts."""
        return ""

    with pytest.raises(TypeError, match="the only keyword-only parameter is the context"):
        tool(two_contexts)

    def not_async() -> str:
        """Sync."""
        return ""

    with pytest.raises(TypeError, match="must be an async function"):
        tool(not_async)  # type: ignore[arg-type]  # the point of the test


def test_binding_checks_the_context() -> None:
    class Other(BaseModel):
        pass

    with pytest.raises(TypeError, match="needs a Greeter context"):
        greet.bind(Other())
    with pytest.raises(TypeError, match="takes no context"):
        divide.bind(Greeter())


async def test_a_toolset_chooses_and_binds_its_tools() -> None:
    tools = build_toolset(Greeter(greeting="Hey", tools=["greet"]), [greet, divide])
    assert [each.definition.name for each in tools] == ["greet"]
    assert (await tools[0]({"name": "Bo"})).output == "Hey, Bo!"
    assert [each.definition.name for each in build_toolset(Greeter(), [greet, divide])] == ["greet", "divide"]
    with pytest.raises(ToolsError, match="no tool named 'shout'; available: greet, divide"):
        build_toolset(Greeter(tools=["shout"]), [greet, divide])
    with pytest.raises(ToolsError, match="listed twice: greet"):
        build_toolset(Greeter(tools=["greet", "greet"]), [greet, divide])


async def test_call_runs_one_tool_directly() -> None:
    tools = build_toolset(Greeter(), [greet, divide])
    result = await call(tools, "divide", {"a": 1, "b": 0})
    assert (result.tool, result.output, result.is_error, result.details) == ("divide", "cannot divide by zero", True, {"a": 1.0})
    assert result.duration >= 0
    with pytest.raises(ToolsError, match="no tool named 'nope' in this toolset; available: greet, divide"):
        await call(tools, "nope", {})


def test_render_call() -> None:
    result = CallResult(tool="divide", arguments={}, output="2.0", is_error=False, details={"exact": True}, duration=0.0012)
    out, err = io.StringIO(), io.StringIO()
    render_call(result, as_json=False, out=out, err=err)
    assert out.getvalue() == "2.0\n"
    assert err.getvalue() == '[details: {"exact": true}]\n[divide: ok · 0.001s]\n'
    out = io.StringIO()
    render_call(result, as_json=True, out=out)
    assert CallResult.model_validate(json.loads(out.getvalue())) == result

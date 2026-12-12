"""Tools defined in config. Async and CLI-free.

A CEL tool's body is a CEL (Common Expression Language) expression over `args`, the arguments the
model sent; the expression's value is the result. CEL has no loops, I/O or side effects and always
terminates, so a tool written in a config file can do nothing but compute its answer:

    component: otter_tools:cel_tool
    config:
      name: add
      description: Add two numbers together.
      parameters: {type: object, properties: {a: {type: integer}, b: {type: integer}}, required: [a, b]}
      cel: args.a + args.b

    method: __call__
    args:
      arguments: {a: 5, b: 6}          # -> ToolOutput(output="11")

A tool is what agent-loop calls: `definition` for the model, and `await tool(arguments)` for a
ToolOutput. Failures the model can act on (arguments that aren't a JSON object, a missing key, a
type CEL can't add) are a ToolOutput with `is_error=True` carrying CEL's own message.
"""

import json
from typing import Annotated

from cel_expr_python import cel as cel_runtime
from pydantic import Field, JsonValue

from otter_agent_loop.interfaces import ToolDefinition, ToolOutput
from otter_core.errors import OtterError
from otter_tools.config import Parameters

__all__ = ["CelTool", "CelToolError", "cel_tool"]

ARGS = "args"
_ARGS_TYPE = cel_runtime.Type.Map(cel_runtime.Type("string"), cel_runtime.Type("dyn"))
_ENV = cel_runtime.NewEnv(variables={ARGS: _ARGS_TYPE})


class CelToolError(OtterError):
    """A CEL tool's expression doesn't compile."""


class CelTool:
    """A tool whose body is a compiled CEL expression. Built by cel_tool."""

    def __init__(self, definition: ToolDefinition, expression: str) -> None:
        try:
            self._program = _ENV.compile(expression)
        except RuntimeError as exc:
            raise CelToolError(f"tool {definition.name!r}: the CEL expression doesn't compile: {exc}") from exc
        self._definition = definition

    @property
    def definition(self) -> ToolDefinition:
        """The tool as the model sees it."""
        return self._definition

    async def __call__(self, arguments: dict[str, JsonValue] | str) -> ToolOutput:
        """Evaluate the expression with `args` bound to `arguments` (a mapping, or JSON text as the
        model sent it). A string value is the output as it is; anything else is JSON text."""
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as exc:
                return ToolOutput(output=f"the arguments are not valid JSON: {exc}", is_error=True)
        if not isinstance(arguments, dict):
            return ToolOutput(output="the arguments must be a JSON object", is_error=True)
        result = self._program.eval(data={ARGS: arguments})
        if result.type().name() == "ERROR":
            return ToolOutput(output=str(result.plain_value()), is_error=True)
        value = result.plain_value()
        return ToolOutput(output=value if isinstance(value, str) else json.dumps(value, default=str))


def cel_tool(
    name: Annotated[str, Field(description="The tool's name, as the model will call it.")],
    cel: Annotated[
        str, Field(description="A CEL expression over `args`, the call's arguments; its value is the result.")
    ],
    description: Annotated[
        str | None, Field(description="What the tool does; the model uses it to decide when to call.")
    ] = None,
    parameters: Annotated[
        Parameters | None, Field(description="JSON Schema for the arguments (an object); omit if it takes none.")
    ] = None,
) -> CelTool:
    """A tool defined in config: its definition, and a CEL expression as its body. The expression
    is compiled here, so one that doesn't compile fails the build."""
    return CelTool(ToolDefinition(name=name, description=description, parameters=parameters), cel)

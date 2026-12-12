"""Write agent-loop tools as typed async functions.

    class Files(Toolset):                        # the context: settings bound when built
        root: Path = Field(description="...")

    @tool
    async def read_file(path: Annotated[str, Field(description="...")], *, ctx: Files) -> str:
        \"\"\"Read a text file.\"\"\"                # the docstring is the tool's description
        ...

    tools = build_toolset(Files(root=...), [read_file, ...])   # Tools: a sequence of agent-loop Tools
    result = await tools.call("read_file", {"path": "x"})       # one call made directly, as a model would

The model sees a function of its arguments only: their JSON Schema comes from the type hints,
and they are checked before the call. A keyword-only parameter is the context, bound when the
tool is built and never shown to the model. A tool reports a failure the model can recover from
by raising ToolError or returning ToolOutput(is_error=True); invalid arguments become such an
output too. Any other exception propagates (agent-loop stops the run), since it is a bug.
"""

import inspect
import json
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, get_type_hints, overload

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, create_model

from otter_agent_loop.interfaces import Tool, ToolDefinition, ToolOutput
from otter_core.errors import OtterError
from otter_tools.config import Toolset
from otter_tools.events import CallResult

__all__ = ["BoundTool", "ToolError", "ToolFunction", "Tools", "ToolsError", "build_toolset", "tool"]

ToolResult = str | ToolOutput
"""What a tool function returns: text for the model, or a ToolOutput with details."""


class ToolError(Exception):
    """Raise inside a tool for a failure the model should see and can recover from."""

    def __init__(self, message: str, *, details: dict[str, JsonValue] | None = None) -> None:
        super().__init__(message)
        self.details = details


class ToolsError(OtterError):
    """A toolset or tool call that can't be built as asked: an unknown tool, a missing context."""


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class ToolFunction:
    """A tool function before its context is bound. `bind(context)` gives an agent-loop Tool."""

    function: Callable[..., Awaitable[ToolResult]]
    definition: ToolDefinition
    arguments: type[BaseModel]
    context_name: str | None
    context_type: type[BaseModel] | None

    @property
    def name(self) -> str:
        return self.definition.name

    def bind(self, context: BaseModel | None = None) -> "BoundTool":
        """The Tool this function is with `context` bound (or none, for a tool that takes none)."""
        if self.context_type is None:
            if context is not None:
                raise TypeError(f"tool {self.name!r} takes no context")
        elif not isinstance(context, self.context_type):
            raise TypeError(f"tool {self.name!r} needs a {self.context_type.__name__} context")
        return BoundTool(self, context)


@dataclass(frozen=True)
class BoundTool:
    """A ToolFunction with its context: an agent-loop Tool."""

    function: ToolFunction
    context: BaseModel | None

    @property
    def definition(self) -> ToolDefinition:
        return self.function.definition

    async def __call__(self, arguments: dict[str, JsonValue] | str) -> ToolOutput:
        parsed = _parse(arguments)
        if isinstance(parsed, ToolOutput):
            return parsed
        try:
            checked = self.function.arguments.model_validate(parsed)
        except ValidationError as exc:
            return ToolOutput(output=f"invalid arguments: {_problems(exc)}", is_error=True)
        kwargs = {name: getattr(checked, name) for name in type(checked).model_fields}
        if self.function.context_name is not None:
            kwargs[self.function.context_name] = self.context
        try:
            result = await self.function.function(**kwargs)
        except ToolError as exc:
            return ToolOutput(output=str(exc), is_error=True, details=exc.details)
        if isinstance(result, str):
            return ToolOutput(output=result)
        if isinstance(result, ToolOutput):
            return result
        raise TypeError(f"tool {self.function.name!r} returned {type(result).__name__}, not str or ToolOutput")


def tool(function: Callable[..., Awaitable[ToolResult]]) -> ToolFunction:
    """Make a tool of an async function. Its name is the function's, its description the
    docstring, and its parameters (all but the keyword-only context) what the model sends."""
    if not inspect.iscoroutinefunction(function):
        raise TypeError(f"tool {function.__name__!r} must be an async function")
    description = inspect.getdoc(function)
    if not description:
        raise TypeError(f"tool {function.__name__!r} needs a docstring: it is the model's description of it")
    hints = get_type_hints(function, include_extras=True)
    fields: dict[str, Any] = {}
    context_name: str | None = None
    context_type: type[BaseModel] | None = None
    for parameter in inspect.signature(function).parameters.values():
        annotation = hints.get(parameter.name)
        if annotation is None:
            raise TypeError(f"tool {function.__name__!r}: parameter {parameter.name!r} needs a type annotation")
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY:
            if context_name is not None or not (isinstance(annotation, type) and issubclass(annotation, BaseModel)):
                raise TypeError(
                    f"tool {function.__name__!r}: the only keyword-only parameter is the context, a pydantic model"
                )
            context_name, context_type = parameter.name, annotation
        elif parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.POSITIONAL_ONLY):
            default = ... if parameter.default is inspect.Parameter.empty else parameter.default
            fields[parameter.name] = (annotation, default)
        else:
            raise TypeError(f"tool {function.__name__!r}: *args and **kwargs can't be described to a model")
    arguments = create_model(f"{function.__name__}_arguments", __base__=_Arguments, **fields)
    definition = ToolDefinition(
        name=function.__name__, description=description, parameters=_schema(arguments.model_json_schema())
    )
    return ToolFunction(function, definition, arguments, context_name, context_type)


def build_toolset(toolset: Toolset, available: Sequence[ToolFunction]) -> "Tools":
    """The Tools `toolset` chooses from `available`, each bound to `toolset` as its context.
    No choice gives all of them."""
    by_name = {function.name: function for function in available}
    chosen = toolset.tools if toolset.tools is not None else list(by_name)
    if unknown := [name for name in chosen if name not in by_name]:
        raise ToolsError(f"no tool named {', '.join(map(repr, unknown))}; available: {', '.join(by_name)}")
    if repeated := sorted({name for name in chosen if chosen.count(name) > 1}):
        raise ToolsError(f"tools are listed twice: {', '.join(repeated)}")
    return Tools(by_name[name].bind(toolset if by_name[name].context_type is not None else None) for name in chosen)


class Tools(Sequence[Tool]):
    """A built toolset: a sequence of agent-loop Tools, which can also be called directly by name,
    as a model would call them (the `call` action), and listed (`definitions`)."""

    def __init__(self, tools: Iterable[Tool]) -> None:
        self._tools = list(tools)

    @overload
    def __getitem__(self, index: int) -> Tool: ...
    @overload
    def __getitem__(self, index: slice) -> Sequence[Tool]: ...
    def __getitem__(self, index: int | slice) -> Tool | Sequence[Tool]:
        return self._tools[index]

    def __len__(self) -> int:
        return len(self._tools)

    def definitions(self) -> list[ToolDefinition]:
        """What a model is shown of each tool: its name, description and parameters."""
        return [each.definition for each in self._tools]

    async def call(
        self,
        name: Annotated[str, Field(min_length=1, description="The tool to call, e.g. read_file.")],
        arguments: Annotated[
            dict[str, JsonValue] | str,
            Field(description="The tool's arguments, as a model would send them: a mapping or JSON text."),
        ] = {},  # noqa: B006  # never mutated
    ) -> CallResult:
        """Call one tool directly, as a model would, timing it."""
        by_name = {each.definition.name: each for each in self._tools}
        if name not in by_name:
            raise ToolsError(f"no tool named {name!r} in this toolset; available: {', '.join(by_name) or 'none'}")
        started = time.perf_counter()
        output = await by_name[name](arguments)
        return CallResult(
            tool=name,
            arguments=arguments,
            output=output.output,
            is_error=output.is_error,
            details=output.details,
            duration=time.perf_counter() - started,
        )


def _parse(arguments: dict[str, JsonValue] | str) -> Mapping[str, JsonValue] | ToolOutput:
    if not isinstance(arguments, str):
        return arguments
    try:
        parsed = json.loads(arguments) if arguments.strip() else {}
    except json.JSONDecodeError as exc:
        return ToolOutput(output=f"invalid arguments: not valid JSON ({exc.msg})", is_error=True)
    if not isinstance(parsed, dict):
        return ToolOutput(output="invalid arguments: must be a JSON object", is_error=True)
    return parsed


def _problems(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors(include_url=False):
        where = ".".join(str(part) for part in error["loc"]) or "arguments"
        parts.append(f"{where}: {error['msg']}")
    return "; ".join(parts)


def _schema(schema: dict[str, Any]) -> dict[str, JsonValue]:
    """The arguments' JSON Schema without pydantic's generated titles, which only add noise."""

    def strip(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: strip(item) for key, item in value.items() if not (key == "title" and isinstance(item, str))}
        if isinstance(value, list):
            return [strip(item) for item in value]
        return value

    stripped: dict[str, JsonValue] = strip(schema)
    return stripped

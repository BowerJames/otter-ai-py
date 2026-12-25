"""Run one tool call, with its hooks. Async and CLI-free.

    result = await run_tool_call(call, executor, tool_timeout=60, hooks=bus, slots=slots, emit=events.append)

It knows no conversation and no session: it returns the ToolOutput, and whoever called it decides
how the model is told. What happens on the way goes to `emit`, in order: the `before_tool_call`
Hook (with a hook bus), a ToolStart unless the hook blocked the call, and the `tool_result` Hook
(with a hook bus, not for a blocked call).

A timeout is an output with `is_error=True`. An executor or handler that raises, raises here; a
hook decision of the wrong shape raises ToolsError.
"""

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, JsonValue, ValidationError

from otter_core.errors import OtterError
from otter_tools.conversation import ToolCallBlock
from otter_tools.events import Hook, ToolStart
from otter_tools.interfaces import BEFORE_TOOL_CALL, TOOL_RESULT, BlockToolCall, HookBus, ToolExecutor, ToolOutput

__all__ = ["ToolEvent", "ToolResult", "ToolsError", "run_tool_call"]

ToolEvent = Hook | ToolStart
"""What running a tool call emits."""


class ToolsError(OtterError):
    """A tool call can't be run as asked: a hook decision of the wrong shape."""


@dataclass(frozen=True)
class ToolResult:
    """How a call ended: its output, and the seconds the tool ran from its ToolStart (0 if blocked)."""

    output: ToolOutput
    duration: float


async def run_tool_call(
    call: ToolCallBlock,
    executor: ToolExecutor,
    *,
    tool_timeout: float | None,
    hooks: HookBus | None,
    slots: asyncio.Semaphore,
    emit: Callable[[ToolEvent], None],
) -> ToolResult:
    """One call: its before_tool_call hook, then (unless blocked) the tool in one of `slots`, for at
    most `tool_timeout` seconds, and its tool_result hook. Each event is emitted as it happens."""
    if hooks is not None:
        payload: dict[str, JsonValue] = {"id": call.id, "name": call.name, "arguments": _parsed(call.arguments)}
        decision = await _emit(hooks, BEFORE_TOOL_CALL, payload, emit)
        if decision is not None:
            verdict = _decision(BlockToolCall, BEFORE_TOOL_CALL, decision)
            if verdict.block:
                return ToolResult(ToolOutput(output=verdict.reason or "", is_error=True), 0.0)
    async with slots:
        emit(ToolStart(tool_call_id=call.id, name=call.name))
        started = time.monotonic()
        output = await _run_tool(call, executor, tool_timeout)
        duration = time.monotonic() - started
    if hooks is not None:  # only calls that reached a tool have a result to inspect
        output = await _tool_result(hooks, call, output, emit)
    return ToolResult(output, duration)


async def _tool_result(
    hooks: HookBus, call: ToolCallBlock, output: ToolOutput, emit: Callable[[ToolEvent], None]
) -> ToolOutput:
    payload: dict[str, JsonValue] = {"id": call.id, "name": call.name, **output.model_dump(mode="json")}
    decision = await _emit(hooks, TOOL_RESULT, payload, emit)
    return output if decision is None else _decision(ToolOutput, TOOL_RESULT, decision)


async def _run_tool(call: ToolCallBlock, executor: ToolExecutor, tool_timeout: float | None) -> ToolOutput:
    try:
        output = await asyncio.wait_for(executor(call), timeout=tool_timeout)
    except TimeoutError:
        return ToolOutput(output=f"the tool timed out after {tool_timeout:g} seconds", is_error=True)
    if not isinstance(output, ToolOutput):
        raise TypeError(f"the tool executor returned {type(output).__name__} for {call.name!r}, not a ToolOutput")
    return output


async def _emit(
    hooks: HookBus, hook: str, payload: dict[str, JsonValue], emit: Callable[[ToolEvent], None]
) -> dict[str, JsonValue] | None:
    decision = await hooks.emit(hook, payload)
    emit(Hook(hook=hook, payload=payload, decision=decision))
    return decision


def _decision[T: BaseModel](shape: type[T], hook: str, decision: dict[str, JsonValue]) -> T:
    try:
        return shape.model_validate(decision)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'decision'}: {e['msg']}" for e in exc.errors())
        raise ToolsError(f"a {hook} decision must be a {shape.__name__} or null: {problems}") from None


def _parsed(arguments: dict[str, JsonValue] | str) -> JsonValue:
    """Arguments for a hook payload: JSON text parsed, text that isn't JSON kept as it is."""
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed: JsonValue = json.loads(arguments)
    except json.JSONDecodeError:
        return arguments
    return parsed

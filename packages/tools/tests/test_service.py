"""Running one tool call: what it returns, what it emits on the way, and what it refuses."""

import asyncio
from typing import Any

import pytest
from pydantic import JsonValue, ValidationError

from otter_tools.config import Tool
from otter_tools.conversation import ToolCallBlock
from otter_tools.interfaces import BlockToolCall, HookBus, ToolExecutor, ToolOutput
from otter_tools.service import ToolEvent, ToolResult, ToolsError, run_tool_call

CALL = ToolCallBlock(type="tool_call", id="c1", name="add", arguments='{"a": 1}')


class Decides:
    """A hook bus with one decision per hook name."""

    def __init__(self, **decisions: dict[str, JsonValue] | None) -> None:
        self.decisions = decisions

    async def emit(self, hook: str, payload: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
        return self.decisions.get(hook)


async def two(call: ToolCallBlock, /) -> ToolOutput:
    return ToolOutput(output="2", details={"id": call.id})


async def running(
    executor: ToolExecutor, hooks: HookBus | None = None, call: ToolCallBlock = CALL, timeout: float | None = 5
) -> tuple[ToolResult, list[dict[str, Any]]]:
    events: list[ToolEvent] = []
    result = await run_tool_call(
        call, executor, tool_timeout=timeout, hooks=hooks, slots=asyncio.Semaphore(1), emit=events.append
    )
    return result, [event.model_dump() for event in events]


async def test_a_call_returns_its_output_and_says_it_started() -> None:
    result, events = await running(two)
    assert result.output == ToolOutput(output="2", details={"id": "c1"})
    assert result.duration >= 0
    assert events == [{"type": "tool_start", "tool_call_id": "c1", "name": "add"}]


async def test_a_blocked_call_never_starts() -> None:
    async def never(call: ToolCallBlock, /) -> ToolOutput:
        raise AssertionError("the tool ran")

    result, events = await running(never, Decides(before_tool_call={"block": True, "reason": "closed"}))
    assert result == ToolResult(ToolOutput(output="closed", is_error=True), 0.0)
    assert [event["type"] for event in events] == ["hook"]
    assert events[0]["payload"] == {"id": "c1", "name": "add", "arguments": {"a": 1}}


async def test_a_tool_result_decision_replaces_the_output() -> None:
    result, events = await running(two, Decides(tool_result={"output": "hidden"}))
    assert result.output == ToolOutput(output="hidden")
    assert [event.get("hook", event["type"]) for event in events] == ["before_tool_call", "tool_start", "tool_result"]


async def test_arguments_that_are_not_json_reach_the_hook_as_text() -> None:
    call = ToolCallBlock(type="tool_call", id="c1", name="add", arguments="{oops")
    _, events = await running(two, Decides(), call)
    assert events[0]["payload"]["arguments"] == "{oops"


async def test_a_timeout_is_an_error_output() -> None:
    async def slow(call: ToolCallBlock, /) -> ToolOutput:
        await asyncio.sleep(60)
        raise AssertionError("not cancelled")

    result, _ = await running(slow, timeout=0.01)
    assert result.output == ToolOutput(output="the tool timed out after 0.01 seconds", is_error=True)


async def test_an_executor_that_raises_raises_and_frees_its_slot() -> None:
    async def broken(call: ToolCallBlock, /) -> ToolOutput:
        raise RuntimeError("bug")

    slots = asyncio.Semaphore(1)
    with pytest.raises(RuntimeError, match="^bug$"):
        await run_tool_call(CALL, broken, tool_timeout=5, hooks=None, slots=slots, emit=lambda event: None)
    assert not slots.locked()


async def test_an_executor_must_return_a_tool_output() -> None:
    async def text(call: ToolCallBlock, /) -> ToolOutput:
        return "2"  # type: ignore[return-value]  # the runtime guard

    with pytest.raises(TypeError, match="returned str for 'add', not a ToolOutput"):
        await running(text)


@pytest.mark.parametrize("hook", ["before_tool_call", "tool_result"])
async def test_a_decision_of_the_wrong_shape_is_refused(hook: str) -> None:
    wrong: dict[str, JsonValue] = {"nope": 1}
    with pytest.raises(ToolsError, match=f"^a {hook} decision must be a "):
        await running(two, Decides(**{hook: wrong}))


def test_blocking_needs_a_reason() -> None:
    with pytest.raises(ValidationError, match="needs a reason"):
        BlockToolCall(block=True)


@pytest.mark.parametrize("name", ["", "has space", "x" * 65])
def test_tool_names_are_checked(name: str) -> None:
    with pytest.raises(ValidationError):
        Tool(name=name)

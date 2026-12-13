"""Run a model in a loop until it answers. Async and CLI-free.

    async with contextlib.aclosing(run(model, tools, system_message=..., messages=...)) as events:
        async for event in events:
            ...

Each turn streams the model with the conversation so far and every tool's definition. If the
turn makes tool calls, they run concurrently (up to `limits.max_parallel_tools`), each with
`limits.tool_timeout`; the assistant message and one tool message per call are added to the
conversation, and the next turn starts. A turn without tool calls ends the run.

Tools fail by returning a ToolOutput with is_error=True; an unknown tool name or a timeout is
reported to the model the same way. A tool that raises has a bug: the exception stops the run.

Given an abort event, the loop checks it before each model call, the first included. Once it is
set, the run ends there with `done`, reason `aborted`: every tool call made so far has its result,
so the conversation can be continued. The loop never clears the event; whoever
passes it in owns it. An event set during a stream or a tool call takes effect once that turn's
tool calls are done.

Given a hook bus, the loop emits `before_tool_call` before each call (a decision may block it)
and `tool_result` after a call that wasn't blocked (a decision may replace the result), and yields a Hook event for each
(interfaces.py describes both). A decision of the wrong shape stops the run with AgentLoopError.

The loop holds no state between runs. otter-agent's persistent agent keeps a conversation and
calls `run` for each prompt.
"""

import asyncio
import json
import time
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from pydantic import BaseModel, JsonValue, ValidationError

from otter_agent_loop.config import Limits
from otter_agent_loop.events import Done, Hook, LoopEvent, ToolMessageEvent, TurnStart
from otter_agent_loop.interfaces import (
    BEFORE_TOOL_CALL,
    TOOL_RESULT,
    BlockToolCall,
    ConversationMessage,
    HookBus,
    Model,
    Tool,
    ToolOutput,
)
from otter_core.errors import OtterError
from otter_model_stream.config import AssistantMessage, ToolCallBlock, ToolMessage
from otter_model_stream.events import AssistantMessageEvent, Finish, ReplyMessage, Usage

__all__ = ["AgentLoopError", "run"]


class AgentLoopError(OtterError):
    """The loop can't run as asked: tools with the same name, a model turn without a message, or a
    hook decision of the wrong shape."""


async def run(
    model: Model,
    tools: Sequence[Tool],
    *,
    system_message: str | None,
    messages: Sequence[ConversationMessage],
    limits: Limits | None = None,
    hooks: HookBus | None = None,
    abort: asyncio.Event | None = None,
) -> AsyncGenerator[LoopEvent]:
    """Run `model` with `tools` from `messages` until a turn makes no tool calls, `limits.max_turns`
    is reached, or `abort` is found set before a model call, emitting tool hook points on `hooks`
    if given. Wrap the result in contextlib.aclosing."""
    limits = limits or Limits()
    by_name = _by_name(tools)
    definitions = [tool.definition for tool in tools]
    conversation = list(messages)
    usages: list[Usage] = []

    for turn in range(1, limits.max_turns + 1):
        if abort is not None and abort.is_set():
            yield Done(reason="aborted", turns=turn - 1, usage=_total(usages))
            return
        yield TurnStart(turn=turn)
        reply: ReplyMessage | None = None
        async with aclosing(
            model(system_message=system_message, messages=conversation, tools=definitions)
        ) as events:
            async for event in events:
                yield event
                if isinstance(event, AssistantMessageEvent):
                    reply = event.message
                elif isinstance(event, Finish) and event.usage is not None:
                    usages.append(event.usage)
        if reply is None:
            raise AgentLoopError(f"turn {turn}: the model's stream ended without an assistant_message event")

        calls: list[ToolCallBlock] = []
        if reply.content:
            assistant = AssistantMessage.model_validate(reply.model_dump(mode="json", exclude_none=True))
            conversation.append(assistant)
            calls = assistant.tool_calls()
        if not calls:
            yield Done(reason="answered", turns=turn, usage=_total(usages))
            return

        for emitted, result in await _call_all(calls, by_name, limits, hooks):
            for hook in emitted:
                yield hook
            yield result
            conversation.append(result.message)

    yield Done(reason="max_turns", turns=limits.max_turns, usage=_total(usages))



def _by_name(tools: Sequence[Tool]) -> dict[str, Tool]:
    by_name: dict[str, Tool] = {}
    for tool in tools:
        name = tool.definition.name
        if name in by_name:
            raise AgentLoopError(f"two tools are named {name!r}; tool names must be unique")
        by_name[name] = tool
    return by_name


async def _call_all(
    calls: Sequence[ToolCallBlock], tools: dict[str, Tool], limits: Limits, hooks: HookBus | None
) -> list[tuple[list[Hook], ToolMessageEvent]]:
    """Every call's hook events and result, in the order the model made the calls."""
    slots = asyncio.Semaphore(limits.max_parallel_tools)

    async def call(block: ToolCallBlock) -> tuple[list[Hook], ToolMessageEvent]:
        async with slots:
            return await _call(block, tools, limits, hooks)

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(call(block)) for block in calls]
    except ExceptionGroup as failed:
        raise failed.exceptions[0] from None  # a tool's or handler's bug: surface it as itself
    return [task.result() for task in tasks]


async def _call(
    block: ToolCallBlock, tools: dict[str, Tool], limits: Limits, hooks: HookBus | None
) -> tuple[list[Hook], ToolMessageEvent]:
    started = time.monotonic()
    emitted: list[Hook] = []
    output: ToolOutput | None = None
    if hooks is not None:
        payload: dict[str, JsonValue] = {"id": block.id, "name": block.name, "arguments": _parsed(block.arguments)}
        decision = await _emit(hooks, BEFORE_TOOL_CALL, payload, emitted)
        if decision is not None:
            verdict = _decision(BlockToolCall, BEFORE_TOOL_CALL, decision)
            if verdict.block:
                output = ToolOutput(output=verdict.reason or "", is_error=True)
    if output is None:
        output = await _run_tool(block, tools, limits)
        if hooks is not None:  # only calls that reached a tool have a result to inspect
            output = await _tool_result(hooks, block, output, emitted)
    result = ToolMessageEvent(
        message=ToolMessage(
            role="tool", tool_call_id=block.id, content=output.output, is_error=output.is_error or None
        ),
        name=block.name,
        details=output.details,
        duration=time.monotonic() - started,
    )
    return emitted, result


async def _tool_result(hooks: HookBus, block: ToolCallBlock, output: ToolOutput, emitted: list[Hook]) -> ToolOutput:
    payload: dict[str, JsonValue] = {"id": block.id, "name": block.name, **output.model_dump(mode="json")}
    decision = await _emit(hooks, TOOL_RESULT, payload, emitted)
    return output if decision is None else _decision(ToolOutput, TOOL_RESULT, decision)


async def _run_tool(block: ToolCallBlock, tools: dict[str, Tool], limits: Limits) -> ToolOutput:
    tool = tools.get(block.name)
    if tool is None:
        available = ", ".join(sorted(tools)) or "none"
        return ToolOutput(output=f"unknown tool {block.name!r}; available tools: {available}", is_error=True)
    try:
        output = await asyncio.wait_for(tool(block.arguments), timeout=limits.tool_timeout)
    except TimeoutError:
        return ToolOutput(output=f"the tool timed out after {limits.tool_timeout:g} seconds", is_error=True)
    if not isinstance(output, ToolOutput):
        raise TypeError(f"tool {block.name!r} returned {type(output).__name__}, not a ToolOutput")
    return output


async def _emit(
    hooks: HookBus, hook: str, payload: dict[str, JsonValue], emitted: list[Hook]
) -> dict[str, JsonValue] | None:
    decision = await hooks.emit(hook, payload)
    emitted.append(Hook(hook=hook, payload=payload, decision=decision))
    return decision


def _decision[T: BaseModel](shape: type[T], hook: str, decision: dict[str, JsonValue]) -> T:
    try:
        return shape.model_validate(decision)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'decision'}: {e['msg']}" for e in exc.errors())
        raise AgentLoopError(f"a {hook} decision must be a {shape.__name__} or null: {problems}") from None


def _parsed(arguments: dict[str, JsonValue] | str) -> JsonValue:
    """Arguments for a hook payload: JSON text parsed, text that isn't JSON kept as it is."""
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed: JsonValue = json.loads(arguments)
    except json.JSONDecodeError:
        return arguments
    return parsed


def _total(usages: Sequence[Usage]) -> Usage | None:
    """Usage summed over turns; an optional count is summed over the turns that reported it."""
    if not usages:
        return None

    def optional(counts: list[int | None]) -> int | None:
        given = [count for count in counts if count is not None]
        return sum(given) if given else None

    return Usage(
        input_tokens=sum(usage.input_tokens for usage in usages),
        output_tokens=sum(usage.output_tokens for usage in usages),
        cache_read_tokens=optional([usage.cache_read_tokens for usage in usages]),
        cache_write_tokens=optional([usage.cache_write_tokens for usage in usages]),
        reasoning_tokens=optional([usage.reasoning_tokens for usage in usages]),
    )

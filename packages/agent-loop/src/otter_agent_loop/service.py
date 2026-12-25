"""Run a model in a loop until it answers. Async and CLI-free.

    async with contextlib.aclosing(
        run(model, tool_definitions=..., tool_executor=..., system_message=..., messages=...)
    ) as events:
        async for event in events:
            ...

Each turn streams the model with the conversation so far and the tool definitions. If the
turn makes tool calls, they run once its assistant message is complete, concurrently (up to
`limits.max_parallel_tools` tools at once), each with `limits.tool_timeout`. Each call's events
are yielded as they happen, so tool messages come in the order the calls finish, and that is the
order they are added to the conversation, after the assistant message. Then the next turn
starts. A turn without tool calls ends the run.

Every call goes to the tool executor, whole; the loop doesn't look at names, so what a call to a
tool never offered becomes is the executor's choice. Calls fail by the executor returning a
ToolOutput with is_error=True; a timeout is reported to the model the same way. An executor that
raises has a bug: the exception stops the run, and the turn's other calls are cancelled.

Given an abort event, the loop checks it before each model call, the first included. Once it is
set, the run ends there with `done`, reason `aborted`: every tool call made so far has its result,
so the conversation can be continued. The loop never clears the event; whoever
passes it in owns it. An event set during a stream or a tool call takes effect once that turn's
tool calls are done.

Given a hook bus, the loop emits `before_tool_call` before each call (a decision may block it)
and `tool_result` after a call that wasn't blocked (a decision may replace the result), and yields a Hook event for each
(otter-tools' interfaces.py describes both). A decision of the wrong shape stops the run with ToolsError.
Running one call is otter-tools' `run_tool_call`; the loop makes each result a tool message.

The loop holds no state between runs. otter-agent-core's persistent agent keeps a conversation and
calls `run` for each prompt.
"""

import asyncio
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from dataclasses import dataclass

from otter_agent_loop.config import Limits
from otter_agent_loop.events import Done, LoopEvent, ToolMessageEvent, TurnStart
from otter_agent_loop.interfaces import ConversationMessage, Model
from otter_core.errors import OtterError
from otter_model_stream.conversation import ToolMessage
from otter_model_stream.events import AssistantMessageEvent
from otter_tools.config import Tool as ToolDefinition
from otter_tools.conversation import ToolCallBlock
from otter_tools.interfaces import HookBus, ToolExecutor
from otter_tools.service import ToolEvent, ToolResult, run_tool_call

__all__ = ["AgentLoopError", "run"]


class AgentLoopError(OtterError):
    """The loop can't run as asked: a model turn without a message."""


async def run(
    model: Model,
    *,
    tool_definitions: Sequence[ToolDefinition],
    tool_executor: ToolExecutor,
    system_message: str | None,
    messages: Sequence[ConversationMessage],
    limits: Limits | None = None,
    hooks: HookBus | None = None,
    abort: asyncio.Event | None = None,
) -> AsyncGenerator[LoopEvent]:
    """Run `model`, offered `tool_definitions`, from `messages`, sending every call it makes to
    `tool_executor`, until a turn makes no tool calls, `limits.max_turns`
    is reached, or `abort` is found set before a model call, emitting tool hook points on `hooks`
    if given. Wrap the result in contextlib.aclosing."""
    limits = limits or Limits()
    definitions = list(tool_definitions)
    conversation = list(messages)

    for turn in range(1, limits.max_turns + 1):
        if abort is not None and abort.is_set():
            yield Done(reason="aborted")
            return
        yield TurnStart(turn=turn)
        ended: AssistantMessageEvent | None = None
        async with aclosing(
            model(system_message=system_message, messages=conversation, tools=definitions)
        ) as events:
            async for event in events:
                yield event
                if isinstance(event, AssistantMessageEvent):
                    ended = event
        if ended is None:
            raise AgentLoopError(f"turn {turn}: the model's stream ended without an assistant_message event")

        calls: list[ToolCallBlock] = []
        if ended.message is not None:
            conversation.append(ended.message)
            calls = ended.message.tool_calls()
        if not calls:
            yield Done(reason="answered")
            return

        async with aclosing(_call_all(calls, tool_executor, limits, hooks)) as tool_events:
            async for tool_event in tool_events:
                yield tool_event
                if isinstance(tool_event, ToolMessageEvent):
                    conversation.append(tool_event.message)

    yield Done(reason="max_turns")


@dataclass(frozen=True)
class _Failed:
    error: Exception


@dataclass(frozen=True)
class _Finished:
    pass


async def _call_all(
    calls: Sequence[ToolCallBlock], executor: ToolExecutor, limits: Limits, hooks: HookBus | None
) -> AsyncGenerator[ToolEvent | ToolMessageEvent]:
    """Run the calls concurrently and yield each one's events as they happen. A call that raises
    stops the others and is raised; so does closing this generator early."""
    slots = asyncio.Semaphore(limits.max_parallel_tools)
    queue: asyncio.Queue[ToolEvent | ToolMessageEvent | _Failed | _Finished] = asyncio.Queue()

    async def call(block: ToolCallBlock) -> None:
        try:
            result = await run_tool_call(
                block, executor, tool_timeout=limits.tool_timeout, hooks=hooks, slots=slots, emit=queue.put_nowait
            )
            queue.put_nowait(_message(block, result))
        except Exception as exc:  # a tool's or handler's bug: surface it as itself
            queue.put_nowait(_Failed(exc))
        finally:
            queue.put_nowait(_Finished())

    tasks = [asyncio.create_task(call(block)) for block in calls]
    try:
        running = len(tasks)
        while running:
            item = await queue.get()
            if isinstance(item, _Finished):
                running -= 1
            elif isinstance(item, _Failed):
                raise item.error
            else:
                yield item
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def _message(call: ToolCallBlock, result: ToolResult) -> ToolMessageEvent:
    """The tool message a call's result adds to the conversation, as the event that announces it."""
    output = result.output
    return ToolMessageEvent(
        message=ToolMessage(role="tool", tool_call_id=call.id, content=output.output, is_error=output.is_error or None),
        name=call.name,
        details=output.details,
        duration=result.duration,
    )

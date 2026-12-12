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

As a component, the `agent` factory gives an Agent: a model, its toolsets, the limits and the
instructions, ready to continue any conversation with `run` (an action):

    component: agent-loop:agent
    config:
      model: !component model-catalog:model:zai-chat
      tools: [!component file-tools:toolset:repo]
      system_message: Answer from the files.

    method: run
    args: {messages: [{role: user, content: What is in the root folder?}]}
"""

import asyncio
import time
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from typing import Annotated

from pydantic import Field

from otter_agent_loop.config import Limits
from otter_agent_loop.events import Done, LoopEvent, ToolResult, Transcript, TurnStart
from otter_agent_loop.interfaces import ConversationMessage, Model, Tool, ToolOutput
from otter_core.components import Built, factory
from otter_core.errors import OtterError
from otter_model_stream.config import AssistantMessage, ToolCallBlock, ToolMessage, check_conversation
from otter_model_stream.config import Message as ConversationItem
from otter_model_stream.events import Finish, Message, ReplyMessage, Usage

__all__ = ["Agent", "AgentLoopError", "agent", "run"]


class AgentLoopError(OtterError):
    """The loop can't run as asked: tools with the same name, or a model turn without a message."""


async def run(
    model: Model,
    tools: Sequence[Tool],
    *,
    system_message: str | None,
    messages: Sequence[ConversationMessage],
    limits: Limits | None = None,
) -> AsyncGenerator[LoopEvent]:
    """Run `model` with `tools` from `messages` until a turn makes no tool calls, or
    `limits.max_turns` is reached. Wrap the result in contextlib.aclosing."""
    limits = limits or Limits()
    by_name = _by_name(tools)
    definitions = [tool.definition for tool in tools]
    conversation = list(messages)
    usages: list[Usage] = []

    for turn in range(1, limits.max_turns + 1):
        yield TurnStart(turn=turn)
        reply: ReplyMessage | None = None
        async with aclosing(
            model(system_message=system_message, messages=conversation, tools=definitions)
        ) as events:
            async for event in events:
                yield event
                if isinstance(event, Message):
                    reply = event.message
                elif isinstance(event, Finish) and event.usage is not None:
                    usages.append(event.usage)
        if reply is None:
            raise AgentLoopError(f"turn {turn}: the model's stream ended without a message event")

        calls: list[ToolCallBlock] = []
        if reply.content:
            assistant = AssistantMessage.model_validate(reply.model_dump(mode="json", exclude_none=True))
            conversation.append(assistant)
            calls = assistant.tool_calls()
        if not calls:
            yield Transcript(messages=conversation)
            yield Done(reason="answered", turns=turn, usage=_total(usages))
            return

        for result in await _call_all(calls, by_name, limits):
            yield result
            conversation.append(
                ToolMessage(role="tool", tool_call_id=result.id, content=result.output, is_error=result.is_error or None)
            )

    yield Transcript(messages=conversation)
    yield Done(reason="max_turns", turns=limits.max_turns, usage=_total(usages))



class Agent:
    """A model with its tools, limits and instructions: it continues a conversation until the
    model answers (`run`), as often as it is asked."""

    def __init__(
        self, model: Model, tools: Sequence[Tool], *, system_message: str | None = None, limits: Limits | None = None
    ) -> None:
        given: list[object] = [model, *tools]
        if not callable(given[0]):
            raise AgentLoopError(f"the model must be callable, not {type(given[0]).__name__}")
        for each in given[1:]:
            if not (callable(each) and hasattr(each, "definition")):
                raise AgentLoopError(f"a tool must be callable and have a definition, not {type(each).__name__}")
        _by_name(tools)
        self.model = model
        self.tools = list(tools)
        self.system_message = system_message
        self.limits = limits or Limits()

    async def run(
        self,
        messages: Annotated[
            list[ConversationItem], Field(min_length=1, description="The conversation to continue, oldest first.")
        ],
    ) -> AsyncGenerator[LoopEvent]:
        """Continue `messages` until the model answers or the turn limit is reached: model-stream's
        events for each turn, a result per tool call, then the transcript and `done`."""
        try:
            check_conversation(messages, [])
        except ValueError as exc:
            raise AgentLoopError(str(exc)) from exc
        async with aclosing(
            run(self.model, self.tools, system_message=self.system_message, messages=messages, limits=self.limits)
        ) as events:
            async for event in events:
                yield event


@factory
def agent(
    model: Annotated[Built[Model], Field(description="A model component: anything that streams a turn when called.")],
    tools: Annotated[
        list[Built[Sequence[Tool]]], Field(description="Toolset components; their tools' names must be unique.")
    ] = [],  # noqa: B006  # validated into a fresh list for each component
    system_message: Annotated[str | None, Field(min_length=1, description="Instructions for the model.")] = None,
    limits: Annotated[Limits, Field(description="What each run may use before it stops.")] = Limits(),
) -> Agent:
    """An agent: a model and its toolsets, run in a loop until the model answers."""
    return Agent(model, [tool for toolset in tools for tool in toolset], system_message=system_message, limits=limits)

def _by_name(tools: Sequence[Tool]) -> dict[str, Tool]:
    by_name: dict[str, Tool] = {}
    for tool in tools:
        name = tool.definition.name
        if name in by_name:
            raise AgentLoopError(f"two tools are named {name!r}; tool names must be unique")
        by_name[name] = tool
    return by_name


async def _call_all(calls: Sequence[ToolCallBlock], tools: dict[str, Tool], limits: Limits) -> list[ToolResult]:
    """Every call's result, in the order the model made the calls."""
    slots = asyncio.Semaphore(limits.max_parallel_tools)

    async def call(block: ToolCallBlock) -> ToolResult:
        async with slots:
            return await _call(block, tools, limits)

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(call(block)) for block in calls]
    except ExceptionGroup as failed:
        raise failed.exceptions[0] from None  # a tool's bug: surface it as itself
    return [task.result() for task in tasks]


async def _call(block: ToolCallBlock, tools: dict[str, Tool], limits: Limits) -> ToolResult:
    started = time.monotonic()
    tool = tools.get(block.name)
    if tool is None:
        available = ", ".join(sorted(tools)) or "none"
        output = ToolOutput(output=f"unknown tool {block.name!r}; available tools: {available}", is_error=True)
    else:
        try:
            output = await asyncio.wait_for(tool(block.arguments), timeout=limits.tool_timeout)
        except TimeoutError:
            output = ToolOutput(output=f"the tool timed out after {limits.tool_timeout:g} seconds", is_error=True)
        if not isinstance(output, ToolOutput):
            raise TypeError(f"tool {block.name!r} returned {type(output).__name__}, not a ToolOutput")
    return ToolResult(
        id=block.id,
        name=block.name,
        output=output.output,
        is_error=output.is_error,
        details=output.details,
        duration=time.monotonic() - started,
    )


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

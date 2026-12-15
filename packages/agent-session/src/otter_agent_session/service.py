"""A persistent agent whose conversation lives in a session store. Async and CLI-free.

    session = await agent_session(model, store, tools, system_message=..., listeners=[listener])
    await session.prompt("What is 5 + 6?")
    await session.wait_for_idle()

agent_session reads the store's entries and rebuilds the conversation from them, then runs an
agent-core agent on it; an empty store is a new session, which gets its SessionStart entry
first. From then on, each message the agent adds to its conversation is appended to the store as
it happens: the `message` of each `user_message`, `assistant_message` (unless null) and
`tool_message` event, before any other listener sees the event.

Rebuilding gives the conversation the agent kept: every message in order, except a turn whose
tool calls don't all have results (a run that failed mid-turn), which agent-core drops too. The
model, tools, system message, limits and hooks are not in the store: they are agent_session's
arguments each time, so switching models is building agent_session again on the same store.

A component:

    session: !component
      factory: otter_agent_session:agent_session
      config:
        model: !id model
        store: !id store
        hooks: !id hooks
        system_message: Answer briefly.
"""

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Annotated

from pydantic import BaseModel, Field

from otter_agent_core.events import UserMessageEvent
from otter_agent_core.interfaces import HookBus, Listener
from otter_agent_core.service import AgentCore, agent_core
from otter_agent_loop.config import Limits
from otter_agent_loop.events import ToolMessageEvent
from otter_agent_loop.interfaces import Model, Tool
from otter_agent_session.conversation import MessageEntry, SessionEntry, SessionStart
from otter_agent_session.interfaces import SessionStore
from otter_core.errors import OtterError
from otter_model_stream.config import check_conversation
from otter_model_stream.conversation import AssistantMessage, ToolMessage
from otter_model_stream.conversation import Message as ConversationItem
from otter_model_stream.events import AssistantMessageEvent

__all__ = ["AgentSession", "AgentSessionError", "agent_session", "rebuild"]


class AgentSessionError(OtterError):
    """The session can't be built: its store or its entries are not what they should be."""


class AgentSession:
    """An agent-core agent whose conversation is recorded in a session store."""

    def __init__(self, core: AgentCore) -> None:
        self._core = core

    async def prompt(self, text: Annotated[str, Field(description="What the user says.")]) -> None:
        """Queue `text` and return at once: it runs, continuing the conversation, after the
        prompts before it."""
        await self._core.prompt(text)

    def is_idle(self) -> bool:
        """True when nothing is running and nothing is queued."""
        return self._core.is_idle()

    async def wait_for_idle(self) -> None:
        """Return once nothing is running and nothing is queued."""
        await self._core.wait_for_idle()

    def abort(self) -> None:
        """Stop the run in progress before its next model call, and drop the queued prompts."""
        self._core.abort()

    def add_listener(self, listener: Listener) -> Callable[[], None]:
        """Send `listener` every event from now on. Returns a function that stops it."""
        return self._core.add_listener(listener)


def rebuild(entries: Sequence[SessionEntry]) -> list[ConversationItem]:
    """The conversation `entries` record, as agent-core kept it: every message in order, except a
    turn whose tool calls don't all have results, which is dropped."""
    if not entries or not isinstance(entries[0], SessionStart):
        raise AgentSessionError("a session's entries must start with its session entry")
    conversation: list[ConversationItem] = []
    turn: AssistantMessage | None = None  # an assistant message whose tool calls await results
    results: list[ToolMessage] = []
    for position, entry in enumerate(entries[1:], start=1):
        if isinstance(entry, SessionStart):
            raise AgentSessionError(f"entries[{position}]: a second session entry")
        message = entry.message
        if isinstance(message, ToolMessage):
            if turn is None:
                raise AgentSessionError(f"entries[{position}]: a tool message that answers no tool call")
            results.append(message)
            if len(results) == len(turn.tool_calls()):  # the turn is complete: keep it
                conversation += [turn, *results]
                turn = None
            continue
        turn = None  # an unfinished turn before this message: its run failed, as agent-core drops it
        if isinstance(message, AssistantMessage) and message.tool_calls():
            turn, results = message, []
        else:
            conversation.append(message)
    try:
        check_conversation(conversation, [])
    except ValueError as exc:
        raise AgentSessionError(f"the session's conversation: {exc}") from exc
    return conversation


def _recorder(store: SessionStore) -> Listener:
    async def record(event: BaseModel) -> None:
        if isinstance(event, UserMessageEvent | ToolMessageEvent):
            await store.append(MessageEntry(message=event.message))
        elif isinstance(event, AssistantMessageEvent) and event.message is not None:
            await store.append(MessageEntry(message=event.message))

    return record


async def agent_session(
    model: Annotated[Model, Field(description="A model component: anything that streams a turn when called.")],
    store: Annotated[
        SessionStore,
        Field(description="A session store component: empty for a new session, or the session to resume."),
    ],
    tools: Annotated[list[Tool], Field(description="Tool components; their names must be unique.")] = [],  # noqa: B006  # validated into a fresh list for each component
    system_message: Annotated[str | None, Field(min_length=1, description="Instructions for the model.")] = None,
    limits: Annotated[Limits, Field(description="What each run may use before it stops.")] = Limits(),
    hooks: Annotated[
        HookBus | None,
        Field(
            description="A hook bus component: the agent's before_run, and the loop's before_tool_call and tool_result."
        ),
    ] = None,
    listeners: Annotated[
        list[Listener], Field(description="Listener components: each receives every event, as it happens.")
    ] = [],  # noqa: B006  # validated into a fresh list for each component
) -> AgentSession:
    """An agent whose conversation is the store's session: rebuilt from its entries, and recorded
    there as it grows."""
    given: object = store  # the runtime guard: a component may be anything
    if not (callable(getattr(given, "entries", None)) and callable(getattr(given, "append", None))):
        raise AgentSessionError(f"the store must have entries and append methods, not {type(given).__name__}")
    entries = await store.entries()
    if not entries:
        start = SessionStart(started=datetime.now(UTC))
        await store.append(start)
        entries = [start]
    core = agent_core(
        model,
        tools,
        system_message=system_message,
        limits=limits,
        hooks=hooks,
        messages=rebuild(entries),
        listeners=[_recorder(store), *listeners],
    )
    return AgentSession(core)

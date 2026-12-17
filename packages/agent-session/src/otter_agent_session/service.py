"""A persistent agent whose conversation lives in a session store. Async and CLI-free.

    session = await agent_session(model, store, extensions=[calculator], system_message=...)
    await session.prompt("What is 5 + 6?")
    await session.wait_for_idle()

agent_session reads the store's entries and rebuilds the conversation from them, then runs an
agent-core agent on it; an empty store is a new session, which gets its SessionStart entry
first. From then on, each message the agent adds to its conversation is appended to the store as
it happens: the `message` of each `user_message`, `assistant_message` (unless null) and
`tool_message` event, before any other listener sees the event.

Rebuilding gives the conversation the agent kept: every message in order, except a turn whose
tool calls don't all have results (a run that failed mid-turn), which agent-core drops too. The
model, extensions, system message and limits are not in the store: they are agent_session's
arguments each time, so switching models is building agent_session again on the same store.

Tools, hook handlers, commands and additions to the system message come only from extensions
(interfaces.py). Before it touches the store, agent_session calls each extension in order with a
context to register them on, and logs each registration at INFO. An extension that raises, a tool
or command name already taken, a hook point the session doesn't emit, or a registration once
setup is over is an AgentSessionError naming the extension: `extensions[<position>] (<name>)`.
The agent's system message is agent_session's `system_message` followed by the additions in
order, a blank line between each; an empty (or blank) addition adds nothing. With no additions,
`system_message` is sent exactly as given, an empty string included. Like the model, it is not
stored. The session's hook bus
is otter-hooks' HookBus over the registered handlers; agent-core emits `before_run` on it and
passes it on to agent-loop.

`await session.command(name, *args, **kwargs)` runs a command at once and returns what its handler
returns. An unknown name, or arguments that don't fit the handler's signature, is an
AgentSessionError raised before the handler runs; what the handler raises reaches the caller
unchanged. Each call is logged at INFO. Commands are not recorded in the store: only the messages
they cause are.

A component:

    session: !component
      factory: otter_agent_session:agent_session
      config:
        model: !id model
        store: !id store
        extensions:
          - !component {factory: otter_calculator:calculator_extension}
        system_message: Answer briefly.
"""

import inspect
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any

from pydantic import BaseModel, Field

from otter_agent_core.events import UserMessageEvent
from otter_agent_core.interfaces import BEFORE_RUN, Listener
from otter_agent_core.service import AgentCore, agent_core
from otter_agent_loop.config import Limits
from otter_agent_loop.events import ToolMessageEvent
from otter_agent_loop.interfaces import BEFORE_TOOL_CALL, TOOL_RESULT, Model, Tool
from otter_agent_session.conversation import MessageEntry, SessionEntry, SessionStart
from otter_agent_session.interfaces import CommandHandler, Extension, SessionStore
from otter_core.errors import OtterError
from otter_hooks.interfaces import Handler
from otter_hooks.service import HookBus
from otter_model_stream.config import check_conversation
from otter_model_stream.conversation import AssistantMessage, ToolMessage
from otter_model_stream.conversation import Message as ConversationItem
from otter_model_stream.events import AssistantMessageEvent

__all__ = ["HOOKS", "AgentSession", "AgentSessionError", "agent_session", "rebuild"]

logger = logging.getLogger(__name__)

HOOKS = (BEFORE_RUN, BEFORE_TOOL_CALL, TOOL_RESULT)
"""The hook points a session emits: agent-core's, then agent-loop's."""


class AgentSessionError(OtterError):
    """The session can't be built: its store or its entries are not what they should be."""


class AgentSession:
    """An agent-core agent whose conversation is recorded in a session store."""

    def __init__(self, core: AgentCore, commands: dict[str, tuple[CommandHandler, str]] | None = None) -> None:
        self._core = core
        self._commands = dict(commands or {})  # name: (handler, the extension that registered it)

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

    def commands(self) -> list[str]:
        """The names of the session's commands, in the order they were registered."""
        return list(self._commands)

    async def command(self, command: str, /, *args: Any, **kwargs: Any) -> Any:
        """Run the command named `command` with these arguments, at once, and return what its
        handler returns."""
        if command not in self._commands:
            raise AgentSessionError(f"no command named {command!r}; {_listing(self.commands())}")
        handler, owner = self._commands[command]
        context = _CommandContext(agent=self)
        call = f"{command}({', '.join([*map(repr, args), *(f'{key}={value!r}' for key, value in kwargs.items())])})"
        try:
            signature: inspect.Signature | None = inspect.signature(handler)
        except (TypeError, ValueError):  # a callable whose signature can't be read: let it decide
            signature = None
        if signature is not None:
            try:
                _check_names(signature, kwargs)  # an unknown name first: the likelier mistake
                signature.bind(context, *args, **kwargs)
            except TypeError as exc:
                raise AgentSessionError(
                    f"command {call} doesn't fit {command}{_without_context(signature)} from {owner}: {exc}"
                ) from None
        logger.info("running command %s from %s", call, owner)
        pending: object = handler(context, *args, **kwargs)
        if not inspect.isawaitable(pending):
            raise AgentSessionError(
                f"command {command!r} from {owner}: its handler must be async; calling it returned {type(pending).__name__}"
            )
        return await pending


@dataclass(frozen=True)
class _CommandContext:
    """What a command handler is given first: the session it was called on."""

    agent: AgentSession


def _listing(names: list[str]) -> str:
    if not names:
        return "the session has no commands"
    return "the session has " + (names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}")


def _check_names(signature: inspect.Signature, kwargs: dict[str, Any]) -> None:
    """Raise TypeError, as binding would, for a keyword the handler doesn't take."""
    parameters = list(signature.parameters.values())[1:]
    if any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters):
        return
    named = {parameter.name for parameter in parameters if parameter.kind is not parameter.POSITIONAL_ONLY}
    for name in kwargs:
        if name not in named:
            raise TypeError(f"got an unexpected keyword argument {name!r}")


def _without_context(signature: inspect.Signature) -> str:
    """A handler's signature as the caller sees it: without the context, and without its return."""
    parameters = list(signature.parameters.values())[1:]
    return str(signature.replace(parameters=parameters, return_annotation=inspect.Signature.empty))


class _Registry:
    """What the extensions registered, with who registered each tool; open only during setup."""

    def __init__(self) -> None:
        self.tools: dict[str, tuple[Tool, str]] = {}
        self.handlers: dict[str, list[Handler]] = {}
        self.commands: dict[str, tuple[CommandHandler, str]] = {}
        self.system_message: list[str] = []
        self.open = True


class _ExtensionContext:
    """One extension's view of the registry: what it registers is attributed to it."""

    def __init__(self, registry: _Registry, extension: str) -> None:
        self._registry = registry
        self._extension = extension

    def register_tool(self, tool: Tool) -> None:
        self._check_open()
        given: object = tool  # the runtime guard: an extension may pass anything
        if not (callable(given) and hasattr(given, "definition")):
            raise AgentSessionError(
                f"{self._extension}: a tool must be callable and have a definition, not {type(given).__name__}"
            )
        name = tool.definition.name
        if name in self._registry.tools:
            owner = self._registry.tools[name][1]
            raise AgentSessionError(f"{self._extension}: a tool named {name!r} is already registered by {owner}")
        self._registry.tools[name] = (tool, self._extension)
        logger.info("%s registered tool %s", self._extension, name)

    def on(self, hook: str, handler: Handler) -> None:
        self._check_open()
        if hook not in HOOKS:
            raise AgentSessionError(
                f"{self._extension}: no hook point named {hook!r}; the session emits "
                f"{', '.join(HOOKS[:-1])} and {HOOKS[-1]}"
            )
        given: object = handler
        if not callable(given):
            raise AgentSessionError(f"{self._extension}: a {hook} handler must be callable, not {type(given).__name__}")
        self._registry.handlers.setdefault(hook, []).append(handler)
        logger.info("%s registered a %s handler", self._extension, hook)

    def register_command(self, name: str, handler: CommandHandler) -> None:
        self._check_open()
        given_name: object = name
        if not isinstance(given_name, str) or not given_name or any(character.isspace() for character in given_name):
            raise AgentSessionError(f"{self._extension}: a command name must be a word without spaces, not {name!r}")
        given: object = handler
        if not callable(given):
            raise AgentSessionError(
                f"{self._extension}: command {name!r}: its handler must be callable, not {type(given).__name__}"
            )
        if name in self._registry.commands:
            owner = self._registry.commands[name][1]
            raise AgentSessionError(f"{self._extension}: a command named {name!r} is already registered by {owner}")
        try:
            inspect.signature(handler).bind_partial(None)
        except TypeError:
            raise AgentSessionError(
                f"{self._extension}: command {name!r}: its handler must take the command context as its first argument"
            ) from None
        except ValueError:
            pass  # a signature that can't be read: checked when the command is called
        self._registry.commands[name] = (handler, self._extension)
        logger.info("%s registered command %s", self._extension, name)

    def append_system_message(self, text: str) -> None:
        self._check_open()
        given: object = text
        if not isinstance(given, str):
            raise AgentSessionError(
                f"{self._extension}: an addition to the system message must be text, not {type(given).__name__}"
            )
        if not text.strip():  # nothing to add: no stray blank lines in the system message
            logger.info("%s appended nothing to the system message: the text was empty", self._extension)
            return
        self._registry.system_message.append(text)
        logger.info("%s appended to the system message", self._extension)

    def _check_open(self) -> None:
        if not self._registry.open:
            raise AgentSessionError(
                f"{self._extension}: extensions can only register while the session is being set up"
            )


async def _set_up(extensions: Sequence[Extension]) -> _Registry:
    """Call each extension in order on its own context; the registry is closed afterwards."""
    registry = _Registry()
    for position, extension in enumerate(extensions):
        given: object = extension  # the runtime guard: a component may be anything
        if not callable(given):
            raise AgentSessionError(f"extensions[{position}]: an extension must be callable, not {type(given).__name__}")
        name = getattr(given, "__name__", None) or type(given).__name__
        label = f"extensions[{position}] ({name})"
        try:
            pending: object = extension(_ExtensionContext(registry, label))
            if not inspect.isawaitable(pending):
                raise AgentSessionError(f"{label}: an extension must be async; calling it returned {type(pending).__name__}")
            await pending
        except AgentSessionError:
            raise
        except Exception as exc:
            raise AgentSessionError(f"{label} failed: {type(exc).__name__}: {exc}") from exc
    registry.open = False
    return registry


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


def _system_message(base: str | None, additions: list[str]) -> str | None:
    """`base` as it is when nothing was added (None, "" and all); otherwise the additions after it,
    or on their own if it is empty."""
    if not additions:
        return base
    return "\n\n".join([*([base] if base else []), *additions])


async def agent_session(
    model: Annotated[Model, Field(description="A model component: anything that streams a turn when called.")],
    store: Annotated[
        SessionStore,
        Field(description="A session store component: empty for a new session, or the session to resume."),
    ],
    extensions: Annotated[
        list[Extension],
        Field(
            description="Extension components, set up in this order: they register the tools, hook handlers, "
            "commands and additions to the system message."
        ),
    ] = [],  # noqa: B006  # validated into a fresh list for each component
    system_message: Annotated[
        str | None,
        Field(
            description="Instructions for the model, sent as given (even empty) unless extensions add to it; "
            "None sends none."
        ),
    ] = None,
    limits: Annotated[Limits, Field(description="What each run may use before it stops.")] = Limits(),
    listeners: Annotated[
        list[Listener], Field(description="Listener components: each receives every event, as it happens.")
    ] = [],  # noqa: B006  # validated into a fresh list for each component
) -> AgentSession:
    """An agent whose conversation is the store's session: rebuilt from its entries, and recorded
    there as it grows. Its tools, hook handlers and commands are what the extensions register, and
    its system message is `system_message` with their additions after it."""
    given: object = store  # the runtime guard: a component may be anything
    if not (callable(getattr(given, "entries", None)) and callable(getattr(given, "append", None))):
        raise AgentSessionError(f"the store must have entries and append methods, not {type(given).__name__}")
    registry = await _set_up(extensions)
    entries = await store.entries()
    if not entries:
        start = SessionStart(started=datetime.now(UTC))
        await store.append(start)
        entries = [start]
    core = agent_core(
        model,
        [tool for tool, _ in registry.tools.values()],
        system_message=_system_message(system_message, registry.system_message),
        limits=limits,
        hooks=HookBus(registry.handlers) if registry.handlers else None,
        messages=rebuild(entries),
        listeners=[_recorder(store), *listeners],
    )
    return AgentSession(core, registry.commands)

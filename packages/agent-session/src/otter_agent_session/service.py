"""A persistent agent whose conversation lives in a session store. Async and CLI-free.

    session = await agent_session(model, store, extensions=[calculator], system_message=...)
    await session.prompt("What is 5 + 6?")
    await session.wait_for_idle()

agent_session reads the store's entries and rebuilds the conversation from them, then runs an
agent-core agent on it; an empty store is a new session, which gets its `session` entry first.
From then on, each message the agent adds to its conversation is appended to the store as it
happens: the `message` of each `user_message`, `assistant_message` (unless null) and
`tool_message` event, before any other listener sees the event. A store keeps entries as a type
and JSON data; conversation.py says what agent-session's three types hold.

Rebuilding reads only those three types: an entry of any other type is someone else's and is
skipped (logged at DEBUG), wherever it is, but one of agent-session's own whose data doesn't fit
its shape fails the build, naming it, since the conversation can't be rebuilt correctly without
it. The first entry must be the `session` entry.

Rebuilding gives the conversation the agent kept: every message in order, except a turn whose
tool calls don't all have results (a run that failed mid-turn), which agent-core drops too. The
model, extensions, system message and limits are not in the store: they are agent_session's
arguments each time, so switching models is building agent_session again on the same store.

Tools, hook handlers, commands, formatters and additions to the system message come only from extensions
(interfaces.py). Before it touches the store, agent_session calls each extension in order with a
context to register them on, and logs each registration at INFO. An extension that raises, a tool
or command name already taken, a hook point the session doesn't emit, or a registration once
setup is over is an AgentSessionError naming the extension: `extensions[<position>] (<name>)`.
The agent's system message is agent_session's `system_message` followed by the additions in
order, a blank line between each; an empty (or blank) addition adds nothing. With no additions,
`system_message` is sent exactly as given: by default "" (sent, and empty, so the model works from
its own abilities), and None sends none. Like the model, it is not stored. The session's hook bus
is otter-hooks' HookBus over the registered handlers; agent-core emits `before_run` on it and
passes it on to agent-loop. Each handler is called with a HookContext and the payload, and each
tool with a RunContext and the arguments. The model is offered the registered tools' definitions,
and the session is agent-loop's tool executor: it runs each call on the registered tool of that
name, and answers a call to any other name with an error output naming the tools there are. The context's `messages` are the agent's conversation so far, the run in
progress included; its `abort`, `prompt` and `add_custom_message` act on the session, and are
logged at INFO naming the extension and the tool or hook. A command handler's `context.agent` is
the session, except that a custom message it adds is logged naming the extension and the command,
and that it alone can `set_model(model)`: agent-core's, for every run that starts afterwards (a
run in progress keeps its model), logged the same way. The session itself has no `set_model`, so
the model changes only through a command an extension provides; the change isn't stored, so a
session built again on the store gets the model its host gives. A tool or handler that doesn't take a
context first is refused when it is registered.

A tool's or hook handler's run context and a command's context can `append_entry(type, data)`: an
entry of the extension's own, logged at INFO naming the extension and where it acts from. The
session's own types (OWN_TYPES), an empty type and data that isn't JSON are refused. Every append,
the session's and the extensions', goes to the store one at a time in the order asked, so an
extension's entry lands among the messages around it; rebuilding skips it. At setup one extension
may `set_model(model)`: the session starts on it instead of the host's model.

Custom messages: an extension registers one formatter per type at setup; then a command's agent,
a tool's or hook handler's run context, or the session itself can `add_custom_message(custom_type,
content)` (the ExtensionContext only registers, so it has none). Adding formats the
content at once (so a formatter's error, an unknown type or output that isn't text or custom
parts is an AgentSessionError for the caller, and nothing is queued), gives the custom message a
new id, and queues it on the agent: it enters the conversation after what is queued before it,
with no model call. Each CustomToolCall part becomes an assistant message with one tool call, id
`custom-<custom message id>-<n>`, and the tool message answering it. The store keeps the custom message (id, type, content), never its messages: rebuilding formats it
again with the formatters registered now, and skips it with a warning if its type has no
formatter, or its formatter raises or returns something else.

`await session.command(name, *args, **kwargs)` runs a command at once and returns what its handler
returns. An unknown name, or arguments that don't fit the handler's signature, is an
AgentSessionError raised before the handler runs; what the handler raises reaches the caller
unchanged. Each call is logged at INFO. Commands are not recorded in the store: only the messages
they cause are.

Presets: `with_extensions(*preset)` wraps a function with agent_session's interface (agent_session
itself, or another preset) and returns one with the same interface whose sessions get the preset's
extensions before the ones given:

    coding_agent = with_extensions(model_extension(my_catalog))(agent_session)
    session = await coding_agent(model, store, [calculator])   # set up: model_extension, calculator

Stacked, the preset nearest the function is set up first: with_extensions(c) over
with_extensions(b) over agent_session gives [b, c, *given], so a preset that builds on another
wraps it. An extension in a preset is made once and called for every session built from it, so it
must keep its per-session state inside its setup call. For one that doesn't, or whose making
should happen per session, give `extension_factory(factory, *args, **kwargs)` instead: the preset
calls the factory with those arguments each time a session is built, in preset order, so each
session gets its own extension; the arguments are checked against the factory when the preset is
made, and a factory that raises fails the build, naming the preset item:

    coding_agent = with_extensions(alpha(), extension_factory(model_extension, api_keys=keys))(agent_session)

The wrapped function keeps its signature (functools.wraps), so otter-dev reads a preset's
parameters as the function's: agent_session's, or a decorated function's own.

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

import asyncio
import functools
import inspect
import logging
import uuid
import warnings
import weakref
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from types import TracebackType
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any, ParamSpec, TypeVar, cast

from pydantic import BaseModel, Field, JsonValue, ValidationError

from otter_agent_core.events import CustomMessageEvent, UserMessageEvent
from otter_agent_core.interfaces import BEFORE_RUN, Listener
from otter_agent_core.service import AgentCore, agent_core
from otter_agent_loop.config import Limits
from otter_agent_loop.events import ToolMessageEvent
from otter_agent_loop.interfaces import BEFORE_TOOL_CALL, TOOL_RESULT, Model, ToolOutput
from otter_agent_session.conversation import (
    CUSTOM_MESSAGE,
    MESSAGE,
    OWN_TYPES,
    SESSION,
    CustomMessageEntry,
    MessageEntry,
    SessionStart,
)
from otter_agent_session.interfaces import (
    AfterSetup,
    Key,
    OnClose,
    CommandHandler,
    CustomAssistantText,
    CustomPart,
    CustomToolCall,
    CustomUserText,
    Extension,
    Formatter,
    ExtensionTool,
    HookHandler,
    ReadOnlySessionStore,
    SessionEntry,
    SessionStore,
)
from otter_core.errors import OtterError
from otter_hooks.interfaces import Decision, Handler, Payload
from otter_hooks.service import HookBus
from otter_model_stream.config import check_conversation
from otter_model_stream.conversation import AssistantMessage, ToolCallBlock, ToolMessage, UserMessage
from otter_model_stream.conversation import Message as ConversationItem
from otter_model_stream.events import AssistantMessageEvent

__all__ = [
    "HOOKS",
    "AgentSession",
    "AgentSessionError",
    "ExtensionFactory",
    "agent_session",
    "extension_factory",
    "rebuild",
    "with_extensions",
]

logger = logging.getLogger(__name__)

HOOKS = (BEFORE_RUN, BEFORE_TOOL_CALL, TOOL_RESULT)
"""The hook points a session emits: agent-core's, then agent-loop's."""


class AgentSessionError(OtterError):
    """The session can't be built: its store or its entries are not what they should be."""


T = TypeVar("T")


def _provided(provided: Mapping[str, tuple[object, str]], key: Key[T], by: str = "") -> tuple[T, str]:
    """What is provided under `key`, and who provided it; an AgentSessionError naming what is
    provided otherwise."""
    given: object = key
    prefix = f"{by}: " if by else ""
    if not isinstance(given, Key):
        raise AgentSessionError(f"{prefix}a key must be a Key, not {type(given).__name__}")
    if key.name not in provided:
        names = list(provided)
        listing = "nothing is provided" if not names else f"provided: {', '.join(names)}"
        raise AgentSessionError(f"{prefix}nothing provides {key.name!r}; {listing}")
    value, owner = provided[key.name]
    return cast(T, value), owner


async def _close(closers: Sequence[tuple[OnClose, str]]) -> list[str]:
    """Run each release, last registered first, whatever the others do. Returns each failure as
    `<extension>: <error>`, having logged it."""
    failures: list[str] = []
    for callback, owner in reversed(closers):
        try:
            called: object = callback()
            if not inspect.isawaitable(called):
                raise TypeError(f"a close callback must be async; calling it returned {type(called).__name__}")
            await called
        except Exception as exc:
            failure = f"{owner}: {type(exc).__name__}: {exc}"
            logger.error("closing: %s", failure)
            failures.append(failure)
        else:
            logger.info("released %s", owner)
    return failures


def _warn_unclosed(owners: list[str]) -> None:
    warnings.warn(
        f"agent session garbage collected without aclose(); never released: {', '.join(owners)}",
        ResourceWarning,
        stacklevel=2,
    )


class _ReadOnlyStore:
    """A session store seen through `entries` alone, so `append` can't be reached from it.
    `start`, while the session start isn't written yet (during setup of a new session), is shown
    as the store's one entry."""

    def __init__(self, store: ReadOnlySessionStore, start: SessionEntry | None = None) -> None:
        self._store = store
        self._start = start

    async def entries(self) -> list[SessionEntry]:
        entries = await self._store.entries()
        if not entries and self._start is not None:
            return [self._start]
        return entries


class AgentSession:
    """An agent-core agent whose conversation is recorded in a session store."""

    def __init__(
        self,
        core: AgentCore,
        store: ReadOnlySessionStore,
        commands: dict[str, tuple[CommandHandler, str]] | None = None,
        formatters: Mapping[str, Formatter] | None = None,
        provided: Mapping[str, tuple[object, str]] | None = None,
        closers: Sequence[tuple[OnClose, str]] = (),
        append: Callable[[str, JsonValue], Awaitable[None]] | None = None,
    ) -> None:
        self._core = core
        self._append = append  # the store's append, one at a time, shared with the recorder
        self._store = _ReadOnlyStore(store)
        self._commands = dict(commands or {})  # name: (handler, the extension that registered it)
        self._formatters = dict(formatters or {})
        self._provided = dict(provided or {})  # key name: (value, the extension that provided it)
        self._closers = list(closers)  # (release, the extension that registered it), in order
        self._closed = False
        # Garbage collection can't await the releases, so an unclosed session only warns. The
        # finalizer must not hold the session: it gets the owners' names alone.
        owners = list(dict.fromkeys(owner for _, owner in self._closers))
        self._finalizer = weakref.finalize(self, _warn_unclosed, owners) if owners else None

    async def aclose(self) -> None:
        """Close the session: abort the run in progress and drop the queued prompts, wait for it to
        stop, then release what the extensions acquired, last registered first. A release that
        fails doesn't stop the others; once all have run, an AgentSessionError names each failure.
        Closing again does nothing, and a closed session refuses prompts, commands and custom
        messages."""
        if self._closed:
            return
        self._closed = True
        if self._finalizer is not None:
            self._finalizer.detach()
        logger.info("closing the session")
        self._core.abort()
        await self._core.wait_for_idle()
        failures = await _close(self._closers)
        if failures:
            raise AgentSessionError(f"closing the session failed: {'; '.join(failures)}")

    async def __aenter__(self) -> "AgentSession":
        return self

    async def __aexit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        await self.aclose()

    def _check_open(self) -> None:
        if self._closed:
            raise AgentSessionError("the session is closed")

    def get(self, key: Key[T]) -> T:
        """What an extension provided under `key`."""
        return _provided(self._provided, key)[0]

    @property
    def store(self) -> ReadOnlySessionStore:
        """The session's entries, read-only."""
        return self._store

    async def prompt(self, text: Annotated[str, Field(description="What the user says.")]) -> None:
        """Queue `text` and return at once: it runs, continuing the conversation, after the
        prompts before it."""
        self._check_open()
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

    def add_custom_message(
        self,
        custom_type: Annotated[str, Field(description="A registered custom message type.")],
        content: Annotated[str, Field(description="The custom message's content.")],
    ) -> None:
        """Queue a custom message and return at once: it enters the conversation, without a model
        call, after what is queued before it."""
        self._add_custom_message(custom_type, content, by=None)

    async def _append_entry(self, type: str, data: JsonValue, *, by: str, source: str) -> None:
        """Append an extension's entry on behalf of `by` (its label), acting from `source` ("the
        note tool"), which the log and errors name. agent-session's own types are refused."""
        self._check_open()
        refused = f"{by} can't append {f'{_a(type)} entry' if type else 'an entry'} from {source}"
        if not type:
            raise AgentSessionError(f"{refused}: its type is empty")
        if type in OWN_TYPES:
            raise AgentSessionError(f"{refused}: {type} entries are agent-session's own")
        try:
            entry = SessionEntry(type=type, data=data)
        except ValidationError as exc:
            raise AgentSessionError(f"{refused}: its data isn't JSON: {exc.errors()[0]['msg']}") from None
        if self._append is None:
            raise AgentSessionError(f"{refused}: the session was built without a store to append to")
        await self._append(entry.type, entry.data)
        logger.info("%s appended %s entry from %s", by, _a(type), source)

    async def _set_model(self, model: Model, *, by: str, source: str) -> None:
        """Switch agent-core's model on behalf of `by` (an extension's label), acting from `source`
        ("the model command"), which only the log names."""
        self._check_open()
        await self._core.set_model(model)
        logger.info("%s set the model from %s", by, source)

    def _add_custom_message(self, custom_type: str, content: str, *, by: str | None, source: str = "") -> None:
        self._check_open()
        """Add on behalf of `by` (an extension's label; None for the host), acting from `source`
        ("the remember tool"), which only the log names."""
        prefix = f"{by}: " if by else ""
        given_type: object = custom_type
        given_content: object = content
        if not isinstance(given_type, str):
            raise AgentSessionError(f"{prefix}a custom message type must be text, not {type(given_type).__name__}")
        if not isinstance(given_content, str):
            raise AgentSessionError(f"{prefix}a custom message's content must be text, not {type(given_content).__name__}")
        if custom_type not in self._formatters:
            raise AgentSessionError(
                f"{prefix}no formatter for custom message type {custom_type!r}; "
                f"{_listing(list(self._formatters), 'no custom message types')}"
            )
        custom_id = str(uuid.uuid4())
        try:
            messages = _format(self._formatters[custom_type], custom_id, custom_type, content)
        except _FormatError as exc:
            raise AgentSessionError(f"{prefix}{exc}") from exc.__cause__
        self._core.add_custom_message(custom_id, custom_type, content, messages)
        logger.info("%sadded a %s custom message%s", f"{by} " if by else "", custom_type, f" from {source}" if source else "")

    async def command(self, command: str, /, *args: Any, **kwargs: Any) -> Any:
        """Run the command named `command` with these arguments, at once, and return what its
        handler returns."""
        self._check_open()
        if command not in self._commands:
            raise AgentSessionError(f"no command named {command!r}; {_listing(self.commands(), 'no commands')}")
        handler, owner = self._commands[command]
        context = _CommandContext(agent=_CommandAgent(self, owner, command))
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


class _CommandAgent:
    """The session as a command handler sees it: the session itself, except that the custom
    messages it adds are logged naming the extension and the command, and that it can set the
    model, logged the same way."""

    def __init__(self, session: AgentSession, extension: str, command: str) -> None:
        self._session = session
        self._extension = extension
        self._command = command

    async def prompt(self, text: str) -> None:
        await self._session.prompt(text)

    def is_idle(self) -> bool:
        return self._session.is_idle()

    async def wait_for_idle(self) -> None:
        await self._session.wait_for_idle()

    def abort(self) -> None:
        self._session.abort()

    def add_listener(self, listener: Listener) -> Callable[[], None]:
        return self._session.add_listener(listener)

    async def command(self, command: str, /, *args: Any, **kwargs: Any) -> Any:
        return await self._session.command(command, *args, **kwargs)

    def commands(self) -> list[str]:
        return self._session.commands()

    @property
    def store(self) -> ReadOnlySessionStore:
        return self._session.store

    def get(self, key: Key[T]) -> T:
        return self._session.get(key)

    def add_custom_message(self, custom_type: str, content: str) -> None:
        self._session._add_custom_message(
            custom_type, content, by=self._extension, source=f"the {self._command} command"
        )

    async def set_model(self, model: Model) -> None:
        await self._session._set_model(model, by=self._extension, source=f"the {self._command} command")


@dataclass(frozen=True)
class _CommandContext:
    """What a command handler is given first: the session it was called on, and a way to append
    the extension's own entries, logged naming the extension and the command."""

    agent: _CommandAgent

    async def append_entry(self, type: str, data: JsonValue) -> None:
        agent = self.agent
        await agent._session._append_entry(type, data, by=agent._extension, source=f"the {agent._command} command")


def _listing(names: list[str], nothing: str) -> str:
    if not names:
        return f"the session has {nothing}"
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
        self.tools: dict[str, tuple[ExtensionTool, str]] = {}
        self.handlers: dict[str, list[tuple[HookHandler, str]]] = {}  # hook: [(handler, its extension)]
        self.commands: dict[str, tuple[CommandHandler, str]] = {}
        self.system_message: list[str] = []
        self.formatters: dict[str, tuple[Formatter, str]] = {}
        self.provided: dict[str, tuple[object, str]] = {}  # key name: (value, its extension)
        self.after_setup: list[tuple[AfterSetup, str]] = []
        self.closers: list[tuple[OnClose, str]] = []  # releases, in the order registered
        self.model: tuple[Model, str] | None = None  # the starting model an extension set, and who
        self.session: AgentSession | None = None  # once built: where custom messages go
        self.open = True


class _ExtensionContext:
    """One extension's view of the registry: what it registers is attributed to it."""

    def __init__(self, registry: _Registry, extension: str, store: ReadOnlySessionStore) -> None:
        self._registry = registry
        self._extension = extension
        self._store = store

    @property
    def store(self) -> ReadOnlySessionStore:
        return self._store

    def register_tool(self, tool: ExtensionTool) -> None:
        self._check_open()
        given: object = tool  # the runtime guard: an extension may pass anything
        if not (callable(given) and hasattr(given, "definition")):
            raise AgentSessionError(
                f"{self._extension}: a tool must be callable and have a definition, not {type(given).__name__}"
            )
        name = tool.definition.name
        try:
            inspect.signature(tool).bind(None, None)
        except TypeError:
            raise AgentSessionError(f"{self._extension}: tool {name!r} must take the run context and the arguments") from None
        except ValueError:
            pass  # a signature that can't be read: it is called as (context, arguments) all the same
        if name in self._registry.tools:
            owner = self._registry.tools[name][1]
            raise AgentSessionError(f"{self._extension}: a tool named {name!r} is already registered by {owner}")
        self._registry.tools[name] = (tool, self._extension)
        logger.info("%s registered tool %s", self._extension, name)

    def on(self, hook: str, handler: HookHandler) -> None:
        self._check_open()
        if hook not in HOOKS:
            raise AgentSessionError(
                f"{self._extension}: no hook point named {hook!r}; the session emits "
                f"{', '.join(HOOKS[:-1])} and {HOOKS[-1]}"
            )
        given: object = handler
        if not callable(given):
            raise AgentSessionError(f"{self._extension}: a {hook} handler must be callable, not {type(given).__name__}")
        try:
            inspect.signature(handler).bind(None, None)
        except TypeError:
            raise AgentSessionError(
                f"{self._extension}: a {hook} handler must take the hook context and the payload"
            ) from None
        except ValueError:
            pass  # a signature that can't be read: it is called as (context, payload) all the same
        self._registry.handlers.setdefault(hook, []).append((handler, self._extension))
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

    def set_model(self, model: Model) -> None:
        self._check_open()
        if not callable(model):
            raise AgentSessionError(f"{self._extension}: the starting model must be callable, not {type(model).__name__}")
        if self._registry.model is not None:
            raise AgentSessionError(
                f"{self._extension} can't set the starting model: {self._registry.model[1]} has set it"
            )
        self._registry.model = (model, self._extension)
        logger.info("%s set the starting model", self._extension)

    def register_formatter(self, custom_type: str, formatter: Formatter) -> None:
        self._check_open()
        given_type: object = custom_type
        if not isinstance(given_type, str) or not given_type or any(character.isspace() for character in given_type):
            raise AgentSessionError(
                f"{self._extension}: a custom message type must be a word without spaces, not {custom_type!r}"
            )
        given: object = formatter
        if not callable(given):
            raise AgentSessionError(
                f"{self._extension}: the formatter for {custom_type!r} must be callable, not {type(given).__name__}"
            )
        if custom_type in self._registry.formatters:
            owner = self._registry.formatters[custom_type][1]
            raise AgentSessionError(
                f"{self._extension}: a formatter for custom message type {custom_type!r} is already registered by {owner}"
            )
        self._registry.formatters[custom_type] = (formatter, self._extension)
        logger.info("%s registered a formatter for %s", self._extension, custom_type)

    def provide(self, key: Key[T], value: T) -> None:
        self._check_open()
        given: object = key
        if not isinstance(given, Key):
            raise AgentSessionError(f"{self._extension}: a key must be a Key, not {type(given).__name__}")
        if key.name in self._registry.provided:
            owner = self._registry.provided[key.name][1]
            raise AgentSessionError(f"{self._extension}: {key.name!r} is already provided by {owner}")
        self._registry.provided[key.name] = (value, self._extension)
        logger.info("%s provided %s", self._extension, key.name)

    def get(self, key: Key[T]) -> T:
        self._check_open()
        value, owner = _provided(self._registry.provided, key, by=self._extension)
        logger.info("%s got %s from %s", self._extension, key.name, owner)
        return value

    def after_setup(self, callback: AfterSetup) -> None:
        self._check_open()
        given: object = callback
        if not callable(given):
            raise AgentSessionError(f"{self._extension}: an after_setup callback must be callable, not {type(given).__name__}")
        self._registry.after_setup.append((callback, self._extension))

    def on_close(self, callback: OnClose) -> None:
        self._check_open()
        given: object = callback
        if not callable(given):
            raise AgentSessionError(f"{self._extension}: a close callback must be callable, not {type(given).__name__}")
        self._registry.closers.append((callback, self._extension))
        logger.info("%s registered a close callback", self._extension)

    async def enter(self, context: AbstractAsyncContextManager[T]) -> T:
        self._check_open()
        given: object = context
        if not (hasattr(given, "__aenter__") and hasattr(given, "__aexit__")):
            raise AgentSessionError(f"{self._extension}: enter takes an async context manager, not {type(given).__name__}")
        value = await context.__aenter__()

        async def exit() -> None:
            await context.__aexit__(None, None, None)

        self._registry.closers.append((exit, self._extension))
        logger.info("%s entered a context to exit on close", self._extension)
        return value

    def _check_open(self) -> None:
        if not self._registry.open:
            raise AgentSessionError(
                f"{self._extension}: extensions can only register while the session is being set up"
            )


async def _set_up(extensions: Sequence[Extension], store: ReadOnlySessionStore) -> _Registry:
    """Call each extension in order on its own context; the registry is closed afterwards. If
    setup fails, what was registered for release is released before the error is raised."""
    registry = _Registry()
    try:
        await _set_up_into(registry, extensions, store)
    except BaseException:
        await _close(registry.closers)  # failures are logged; the setup error is the one raised
        raise
    return registry


async def _set_up_into(registry: _Registry, extensions: Sequence[Extension], store: ReadOnlySessionStore) -> None:
    for position, extension in enumerate(extensions):
        given: object = extension  # the runtime guard: a component may be anything
        if not callable(given):
            raise AgentSessionError(f"extensions[{position}]: an extension must be callable, not {type(given).__name__}")
        name = getattr(given, "__name__", None) or type(given).__name__
        label = f"extensions[{position}] ({name})"
        try:
            pending: object = extension(_ExtensionContext(registry, label, store))
            if not inspect.isawaitable(pending):
                raise AgentSessionError(f"{label}: an extension must be async; calling it returned {type(pending).__name__}")
            await pending
        except AgentSessionError:
            raise
        except Exception as exc:
            raise AgentSessionError(f"{label} failed: {type(exc).__name__}: {exc}") from exc
    registry.open = False  # after_setup callbacks run once nothing more can be registered
    for callback, owner in registry.after_setup:
        try:
            called: object = callback()
            if not inspect.isawaitable(called):
                raise AgentSessionError(
                    f"{owner}: an after_setup callback must be async; calling it returned {type(called).__name__}"
                )
            await called
        except AgentSessionError:
            raise
        except Exception as exc:
            raise AgentSessionError(f"{owner}: its after_setup callback failed: {type(exc).__name__}: {exc}") from exc


class _FormatError(Exception):
    """A formatter raised, or returned something that isn't text or custom parts."""


_OUTPUT = "a formatter returns text, CustomUserText, CustomAssistantText, CustomToolCall or a sequence of them"


def _parts(output: object, custom_type: str) -> list[CustomPart]:
    if isinstance(output, str):
        return [CustomUserText(text=output)]
    if isinstance(output, CustomUserText | CustomAssistantText | CustomToolCall):
        return [output]
    if isinstance(output, Sequence) and not isinstance(output, bytes):
        items = list(output)
        for position, item in enumerate(items):
            if not isinstance(item, CustomUserText | CustomAssistantText | CustomToolCall):
                raise _FormatError(
                    f"the formatter for custom message type {custom_type!r} returned a sequence with "
                    f"{_a(type(item).__name__)} at [{position}]; {_OUTPUT}"
                )
        return items
    raise _FormatError(
        f"the formatter for custom message type {custom_type!r} returned {_a(type(output).__name__)}; {_OUTPUT}"
    )


def _a(name: str) -> str:
    return f"{'an' if name[:1].lower() in 'aeiou' else 'a'} {name}"


def _format(formatter: Formatter, custom_id: str, custom_type: str, content: str) -> list[ConversationItem]:
    """What the model sees of a custom message: its formatter's parts as messages, empty text left
    out, each tool call with an id made from the custom message's."""
    try:
        output: object = formatter(content)
    except Exception as exc:
        raise _FormatError(
            f"the formatter for custom message type {custom_type!r} raised {type(exc).__name__}: {exc}"
        ) from exc
    messages: list[ConversationItem] = []
    calls = 0
    for part in _parts(output, custom_type):
        if isinstance(part, CustomUserText):
            if part.text:
                messages.append(UserMessage(role="user", content=part.text))
        elif isinstance(part, CustomAssistantText):
            if part.text:
                messages.append(AssistantMessage(role="assistant", content=part.text))
        else:
            call_id = f"custom-{custom_id}-{calls}"
            calls += 1
            call = ToolCallBlock(type="tool_call", id=call_id, name=part.name, arguments=part.arguments)
            messages.append(AssistantMessage(role="assistant", content=[call]))
            messages.append(
                ToolMessage(role="tool", tool_call_id=call_id, content=part.output, is_error=part.is_error or None)
            )
    return messages


Shape = TypeVar("Shape", SessionStart, MessageEntry, CustomMessageEntry)


def _read(entry: SessionEntry, position: int, shape: type[Shape]) -> Shape:
    """An entry of one of agent-session's types, as its shape; data that doesn't fit is an error."""
    try:
        return shape.model_validate(entry.data)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(str(part) for part in error['loc']) or 'data'}: {error['msg']}" for error in exc.errors())
        raise AgentSessionError(f"entries[{position}]: a {entry.type} entry's data doesn't fit: {problems}") from None


def rebuild(
    entries: Sequence[SessionEntry], formatters: Mapping[str, Formatter] | None = None
) -> list[ConversationItem]:
    """The conversation `entries` record, as agent-core kept it: every message in order, except a
    turn whose tool calls don't all have results, which is dropped. Each custom message is
    formatted with `formatters`; one that can't be (no formatter for its type, or the formatter
    raises or returns something else) is left out, with a warning. Entries of types other than
    agent-session's three are skipped; one of its own whose data doesn't fit is an error."""
    formatters = formatters or {}
    if not entries or entries[0].type != SESSION:
        raise AgentSessionError("a session's entries must start with its session entry")
    _read(entries[0], 0, SessionStart)
    conversation: list[ConversationItem] = []
    turn: AssistantMessage | None = None  # an assistant message whose tool calls await results
    results: list[ToolMessage] = []
    for position, raw in enumerate(entries[1:], start=1):
        if raw.type == SESSION:
            raise AgentSessionError(f"entries[{position}]: a second session entry")
        if raw.type not in (MESSAGE, CUSTOM_MESSAGE):
            logger.debug("entries[%d]: skipped an entry of type %r", position, raw.type)
            continue  # someone else's entry: it doesn't break up a turn either
        if raw.type == CUSTOM_MESSAGE:
            entry = _read(raw, position, CustomMessageEntry)
            turn = None  # an unfinished turn before it: its run failed, as agent-core drops it
            if entry.custom_type not in formatters:
                logger.warning(
                    "entries[%d]: no formatter for custom message type %r; the model won't see it",
                    position,
                    entry.custom_type,
                )
                continue
            try:
                conversation += _format(formatters[entry.custom_type], entry.id, entry.custom_type, entry.content)
            except _FormatError as exc:
                logger.warning("entries[%d]: %s; the model won't see it", position, exc)
            continue
        message = _read(raw, position, MessageEntry).message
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


class _RunContext:
    """What one tool call or hook handler is given: the session, seen as safe while the run waits.
    `source` says where it acts from in the logs ("the stop tool", "a tool_result handler")."""

    def __init__(self, session: AgentSession, extension: str, source: str) -> None:
        self._session = session
        self._extension = extension
        self._source = source

    @property
    def messages(self) -> list[ConversationItem]:
        return self._session._core.messages()

    @property
    def store(self) -> ReadOnlySessionStore:
        return self._session.store

    def get(self, key: Key[T]) -> T:
        return self._session.get(key)

    def abort(self) -> None:
        logger.info("%s aborted the run from %s", self._extension, self._source)
        self._session.abort()

    async def prompt(self, text: str) -> None:
        logger.info("%s queued a prompt from %s", self._extension, self._source)
        await self._session.prompt(text)

    def add_custom_message(self, custom_type: str, content: str) -> None:
        self._session._add_custom_message(custom_type, content, by=self._extension, source=self._source)

    async def append_entry(self, type: str, data: JsonValue) -> None:
        await self._session._append_entry(type, data, by=self._extension, source=self._source)


class _HookContext(_RunContext):
    """A run context for one emit of a hook point."""

    def __init__(self, session: AgentSession, extension: str, hook: str) -> None:
        super().__init__(session, extension, f"a {hook} handler")
        self._hook = hook

    @property
    def hook(self) -> str:
        return self._hook


class _ToolExecutor:
    """agent-loop's tool executor over the registered tools: each call runs on the tool of that
    name with a run context; a call to any other name is an error output the model can act on."""

    def __init__(self, registry: _Registry) -> None:
        self._registry = registry

    async def __call__(self, call: ToolCallBlock, /) -> ToolOutput:
        registered = self._registry.tools.get(call.name)
        if registered is None:
            available = ", ".join(sorted(self._registry.tools)) or "none"
            return ToolOutput(output=f"unknown tool {call.name!r}; available tools: {available}", is_error=True)
        tool, extension = registered
        session = self._registry.session
        if session is None:  # tools only run once the session is built
            raise AgentSessionError(f"{extension}: tool {call.name!r} ran before the session was built")
        context = _RunContext(session, extension, f"the {call.name} tool")
        return await tool(context, call.arguments)


def _bus(registry: _Registry) -> HookBus | None:
    """otter-hooks' bus over the registered handlers, each called with a context for its emit."""
    if not registry.handlers:
        return None

    def bound(hook: str, handler: HookHandler, extension: str) -> Handler:
        async def call(payload: Payload) -> Decision | None:
            session = registry.session
            if session is None:  # the bus only runs once the session is built
                raise AgentSessionError(f"{extension}: a {hook} handler ran before the session was built")
            return await handler(_HookContext(session, extension, hook), payload)

        return call

    return HookBus(
        {hook: [bound(hook, handler, extension) for handler, extension in handlers] for hook, handlers in registry.handlers.items()}
    )


class _Appender:
    """The store's append, one at a time and in the order asked, for the session's own entries and
    the extensions' alike, so a store never sees two appends at once."""

    def __init__(self, store: SessionStore) -> None:
        self._store = store
        self._lock = asyncio.Lock()  # waiters acquire it in the order they asked

    async def __call__(self, type: str, data: JsonValue) -> None:
        async with self._lock:
            await self._store.append(type, data)


def _recorder(append: _Appender) -> Listener:
    async def record(event: BaseModel) -> None:
        if isinstance(event, UserMessageEvent | ToolMessageEvent):
            await append(MESSAGE, MessageEntry(message=event.message).model_dump(mode="json"))
        elif isinstance(event, AssistantMessageEvent) and event.message is not None:
            await append(MESSAGE, MessageEntry(message=event.message).model_dump(mode="json"))
        elif isinstance(event, CustomMessageEvent):
            custom = CustomMessageEntry(id=event.id, custom_type=event.custom_type, content=event.content)
            await append(CUSTOM_MESSAGE, custom.model_dump(mode="json"))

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
            "commands, custom message formatters and additions to the system message."
        ),
    ] = [],  # noqa: B006  # validated into a fresh list for each component
    system_message: Annotated[
        str | None,
        Field(
            description="Instructions for the model, sent as given (by default empty) unless extensions add "
            "to it; None sends none."
        ),
    ] = "",
    limits: Annotated[Limits, Field(description="What each run may use before it stops.")] = Limits(),
    listeners: Annotated[
        list[Listener], Field(description="Listener components: each receives every event, as it happens.")
    ] = [],  # noqa: B006  # validated into a fresh list for each component
) -> AgentSession:
    """An agent whose conversation is the store's session: rebuilt from its entries, and recorded
    there as it grows. Its tools, hook handlers, commands and custom message formatters are what the
    extensions register, and its system message is `system_message` with their additions after it."""
    given: object = store  # the runtime guard: a component may be anything
    if not (callable(getattr(given, "entries", None)) and callable(getattr(given, "append", None))):
        raise AgentSessionError(f"the store must have entries and append methods, not {type(given).__name__}")
    entries = await store.entries()
    start = None
    if not entries:
        start = SessionEntry(type=SESSION, data=SessionStart(started=datetime.now(UTC)).model_dump(mode="json"))
    # Setup sees a new session's start, which is only written once setup has succeeded: a session
    # that fails to build leaves its store as it was.
    registry = await _set_up(extensions, _ReadOnlyStore(store, start))
    append = _Appender(store)
    try:
        if start is not None:
            await append(start.type, start.data)
            entries = [start]
        formatters = {custom_type: formatter for custom_type, (formatter, _) in registry.formatters.items()}
        core = agent_core(
            registry.model[0] if registry.model is not None else model,
            [tool.definition for tool, _ in registry.tools.values()],
            _ToolExecutor(registry),
            system_message=_system_message(system_message, registry.system_message),
            limits=limits,
            hooks=_bus(registry),
            messages=rebuild(entries, formatters),
            listeners=[_recorder(append), *listeners],
        )
    except BaseException:  # the session won't be built: release what the extensions acquired
        await _close(registry.closers)
        raise
    session = AgentSession(core, store, registry.commands, formatters, registry.provided, registry.closers, append)
    registry.session = session
    return session


SessionFactory = TypeVar("SessionFactory", bound=Callable[..., Awaitable[AgentSession]])
P = ParamSpec("P")


def _name(callable_: object) -> str:
    return str(getattr(callable_, "__name__", None) or type(callable_).__name__)


class ExtensionFactory:
    """A factory and its arguments, for a preset: called each time a session is built, so each
    session gets its own extension. Made with extension_factory."""

    def __init__(self, factory: Callable[..., Extension], args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        self.factory = factory
        self.args = args
        self.kwargs = kwargs
        self.name = _name(factory)

    def make(self) -> Extension:
        """A new extension: the factory called with its arguments."""
        return self.factory(*self.args, **self.kwargs)

    def __repr__(self) -> str:
        return f"extension_factory({self.name})"


def extension_factory(factory: Callable[P, Extension], /, *args: P.args, **kwargs: P.kwargs) -> ExtensionFactory:
    """`factory` and these arguments, for a preset (with_extensions) to call for each session.

    The arguments are checked against the factory's signature now, not when a session is built.
    """
    given: object = factory  # the runtime guard
    if not callable(given):
        raise AgentSessionError(f"extension_factory: the factory must be callable, not {type(given).__name__}")
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):  # no signature to check against (some builtins): calling it will tell
        signature = None
    if signature is not None:
        try:
            signature.bind(*args, **kwargs)
        except TypeError as exc:
            raise AgentSessionError(f"extension_factory: {_name(factory)} can't take these arguments: {exc}") from None
    return ExtensionFactory(factory, args, kwargs)


def with_extensions(*preset: Extension | ExtensionFactory) -> Callable[[SessionFactory], SessionFactory]:
    """Wrap a function with agent_session's interface so its sessions get these extensions first.

    The result has the function's signature; it passes on every argument as given, except that
    `extensions` becomes the preset's followed by the ones given. An extension in the preset is
    shared by every session; an extension_factory is called for each, in preset order. Stacked, the
    preset nearest the function comes first.
    """
    for position, extension in enumerate(preset):
        given: object = extension  # the runtime guard: a preset may be built from anything
        if not isinstance(given, ExtensionFactory) and not callable(given):
            raise AgentSessionError(
                f"with_extensions: preset[{position}] must be an extension or an extension_factory, "
                f"not {type(given).__name__}"
            )

    def make() -> list[Extension]:
        made: list[Extension] = []
        for position, item in enumerate(preset):
            if not isinstance(item, ExtensionFactory):
                made.append(item)
                continue
            try:
                made.append(item.make())
            except Exception as exc:
                raise AgentSessionError(
                    f"preset[{position}] ({item.name}): making the extension failed: {type(exc).__name__}: {exc}"
                ) from exc
        return made

    def decorate(factory: SessionFactory) -> SessionFactory:
        name = getattr(factory, "__name__", type(factory).__name__)
        if not inspect.iscoroutinefunction(factory):
            raise AgentSessionError(f"with_extensions wraps an async function like agent_session; {name} isn't one")
        signature = inspect.signature(factory)
        if "extensions" not in signature.parameters:
            raise AgentSessionError(
                f"with_extensions wraps a function with an extensions parameter, like agent_session; {name} has none"
            )

        @functools.wraps(factory)
        async def with_preset(*args: Any, **kwargs: Any) -> AgentSession:
            bound = signature.bind(*args, **kwargs)
            given = bound.arguments.get("extensions", [])
            if not isinstance(given, list | tuple):
                raise AgentSessionError(f"extensions must be a list of extensions, not {type(given).__name__}")
            bound.arguments["extensions"] = [*make(), *given]
            return await factory(*bound.args, **bound.kwargs)

        return cast(SessionFactory, with_preset)

    return decorate

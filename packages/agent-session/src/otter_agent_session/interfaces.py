"""What a session is given besides agent-core's parts: the store its entries live in, and the
extensions that give it tools, hook handlers and commands.

A store holds one session. Which one is the store's own business (a file it was built for, the
entries in its config): agent_session only reads its entries and appends to them.

An extension is an async callable that agent_session calls once, in order, with an
ExtensionContext, before it builds the agent. It registers what it brings: tools the model may
call, handlers for the hook points the session emits (agent-core's `before_run`, agent-loop's
`before_tool_call` and `tool_result`; their payloads and decisions are described there), and
commands, and additions to the system message. Handlers of a hook run in the order they were
registered, and the first decision wins.

A hook handler is `async (context: HookContext, payload) -> decision | None`, and an extension's
tool is a `definition` and `async (context: RunContext, arguments) -> ToolOutput`. The run waits
for both, so the context offers only what is safe meanwhile (RunContext): the conversation so far
(the run in progress included), aborting the run, queuing a prompt (it runs after this run; never
waited for) and adding a custom message; a HookContext also says which hook it is. Neither can
wait for the agent or run commands: that would wait for the run, which waits for them. The session
wraps each tool into agent-loop's Tool, a call on the arguments alone. Registering is only possible while extensions are being
set up: once agent_session returns, the session's tools, handlers, commands and system message are
fixed.

The system message is the session's own (agent_session's `system_message`), then each addition in
the order it was made, a blank line between each. It never changes while the session runs, so a
prompt cache keeps it, and no extension can see or change another's text.

The ExtensionContext only registers, and only during setup. Acting at runtime goes through the
context each primitive is given: a command handler's `context.agent`, a tool's or hook handler's
run context.

A custom message is a type and a string of content, kept in the session. An extension registers
a formatter for a type at setup (one per type); a command (through its context's agent), a tool or
a hook handler (through its run context) adds custom messages of any registered type with
`add_custom_message(custom_type, content)`, and so can the host, on the session. Adding
returns at once: the message queues behind any running or queued prompts, then enters the
conversation without a model call. The formatter decides what the model sees of it: a string
(user text), a part, or a sequence of parts (CustomUserText, CustomAssistantText, CustomToolCall);
empty text or nothing at all hides it. The session turns the parts into messages and gives each
tool call an id made from the custom message's id, so a formatter can't produce an invalid
conversation. Formatters are synchronous and pure: they run when a message is added and again
each time the session is rebuilt, and should make the same messages each time.

Tools, hook handlers and commands can write their own entries to the session's store with
`await context.append_entry(type, data)`: any type but agent-session's own (session, message,
custom_message), and JSON data. Appends go to the store one at a time, in the order they were
made, among the messages the session records; rebuilding skips them, so they never reach the
model. An extension reads them back through `store`, at setup or at runtime.

An extension can set the session's starting model at setup with `api.set_model(model)`, in place
of the model the host gave agent_session; only one extension may. Once the session runs, a
command's `context.agent.set_model(model)` switches it for the runs that start afterwards.

A command is a name and an async handler whose first argument is an ExtensionCommandContext,
followed by the command's own arguments. `await session.command(name, *args, **kwargs)` calls
`handler(context, *args, **kwargs)` at once (it isn't queued like a prompt) and returns what the
handler returns; the context's `agent` is the session, so a command can prompt it, wait for it or
call other commands.

Extensions build on each other through extension points. During setup an extension provides an
object under a typed Key (`api.provide(KEY, value)`), and extensions after it get that object
(`api.get(KEY)`, typed by the key) and add to it; the key and the object's Protocol belong in the
provider's package. Extensions are set up in the order listed, so a provider comes before those
that build on it. `api.after_setup(callback)` runs once every extension is set up, in the order
registered: a provider can fix what was added there. Tools, hook handlers and commands can get a
provided object at runtime too (`context.get(KEY)`, `context.agent.get(KEY)`), as can the host
(`session.get(KEY)`). What is provided lives as long as the session built: each build sets
extensions up again.

What an extension acquires at setup and must release (a subprocess, a watcher, a temporary
directory) it registers a release for: `api.on_close(callback)`, or `await api.enter(cm)` for an
async context manager, which enters it and exits it on close. `await session.aclose()` (or leaving
`async with session:`) aborts any run in progress, waits for it to stop, then runs every release
in reverse order of registration; one that fails doesn't stop the others. A session that fails to
build releases what was registered before raising. Garbage collection can't release anything
(it can't await): a session with releases that is collected unclosed only warns
(ResourceWarning). What doesn't belong to the session, such as a client built as a component and
passed in, stays its host's to close.
"""

from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any, Generic, Protocol, TypeVar

from pydantic import Field, JsonValue

from otter_agent_core.interfaces import Listener
from otter_agent_loop.interfaces import Model, ToolDefinition, ToolOutput
from otter_core.config import BaseConfig
from otter_hooks.interfaces import Decision, Payload
from otter_model_stream.conversation import Message

__all__ = [
    "AfterSetup",
    "Agent",
    "CommandHandler",
    "CustomAssistantText",
    "CustomPart",
    "CustomToolCall",
    "CustomUserText",
    "Extension",
    "ExtensionCommandContext",
    "ExtensionContext",
    "ExtensionTool",
    "Formatter",
    "FormatterOutput",
    "HookContext",
    "HookHandler",
    "Key",
    "OnClose",
    "ReadOnlySessionStore",
    "RunContext",
    "SessionEntry",
    "SessionStore",
]


T = TypeVar("T")


class Key(Generic[T]):
    """Names what an extension provides, and its type: `SHELL: Key[Shell] = Key("shell")`. Keys
    are equal when their names are, so a name is provided once."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Key) and other.name == self.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __repr__(self) -> str:
        return f"Key({self.name!r})"


AfterSetup = Callable[[], Awaitable[None]]
"""Called once every extension is set up: `async () -> None`."""

OnClose = Callable[[], Awaitable[None]]
"""Called when the session closes, to release something: `async () -> None`."""


class SessionEntry(BaseConfig):
    """One entry of a session, as a store keeps it: a type, and JSON data whose shape the type
    names. A store knows nothing of what entries mean; whoever reads them narrows the types it
    knows (agent-session's are in conversation.py) and skips the rest."""

    type: str = Field(min_length=1, description="What kind of entry this is; it names the shape of `data`.")
    data: JsonValue = Field(description="The entry's content, as JSON.")


class ReadOnlySessionStore(Protocol):
    """One session's entries, to read. What the session records is more than the model sees: a
    hidden custom message is there, and so is a failed run's unfinished turn, which rebuilding
    leaves out."""

    async def entries(self) -> list[SessionEntry]:
        """Every entry, oldest first; empty for a session that hasn't started."""
        ...


class SessionStore(ReadOnlySessionStore, Protocol):
    """One session's entries, append-only."""

    async def append(self, type: str, data: JsonValue) -> None:
        """Add an entry of `type` with `data` at the end. Entries are never changed or removed."""
        ...


class CustomUserText(BaseConfig):
    """Text the model sees from the user."""

    text: str = Field(description="The text; empty adds nothing.")


class CustomAssistantText(BaseConfig):
    """Text the model sees as its own earlier answer."""

    text: str = Field(description="The text; empty adds nothing.")


class CustomToolCall(BaseConfig):
    """A tool call and its result, as if the model had called the tool. The session gives the call its id."""

    name: str = Field(min_length=1, description="The tool called.")
    arguments: dict[str, JsonValue] = Field(default_factory=dict, description="The arguments it was called with.")
    output: str = Field(description="What the tool returned, as text.")
    is_error: bool = Field(default=False, description="Whether the call failed; the output says why.")


CustomPart = CustomUserText | CustomAssistantText | CustomToolCall
"""One piece of what the model sees of a custom message."""

FormatterOutput = str | CustomPart | Sequence[CustomPart]
"""What a formatter returns: a string is CustomUserText; empty text or an empty sequence hides it."""


class Formatter(Protocol):
    """Makes a custom message's content into what the model sees: synchronous and pure."""

    def __call__(self, content: str, /) -> FormatterOutput: ...


class Agent(Protocol):
    """The session, as a command handler sees it. It can also do one thing the session itself
    can't: `set_model`, so a host switches models only through a command an extension provides."""

    async def prompt(self, text: str) -> None:
        """Queue `text`; it runs after the prompts before it."""
        ...

    def is_idle(self) -> bool:
        """True when nothing is running and nothing is queued."""
        ...

    async def wait_for_idle(self) -> None:
        """Return once nothing is running and nothing is queued."""
        ...

    def abort(self) -> None:
        """Stop the run in progress before its next model call, and drop the queued prompts."""
        ...

    def add_listener(self, listener: Listener) -> Callable[[], None]:
        """Send `listener` every event from now on; returns a function that stops it."""
        ...

    async def command(self, command: str, /, *args: Any, **kwargs: Any) -> Any:
        """Run the command named `command` with these arguments; returns what its handler returns."""
        ...

    def add_custom_message(self, custom_type: str, content: str) -> None:
        """Queue a custom message of a registered type; returns at once."""
        ...

    async def set_model(self, model: Model) -> None:
        """Use `model` for every run that starts from now on; a run in progress keeps its model.
        Nothing is stored: a session built again on the store gets the model its host gives."""
        ...

    def commands(self) -> list[str]:
        """The names of the session's commands, in the order they were registered."""
        ...

    @property
    def store(self) -> ReadOnlySessionStore:
        """The session's entries, read-only."""
        ...

    def get(self, key: Key[T]) -> T:
        """What an extension provided under `key`."""
        ...


class ExtensionCommandContext(Protocol):
    """What a command handler is given first."""

    @property
    def agent(self) -> Agent:
        """The session the command was called on."""
        ...

    async def append_entry(self, type: str, data: JsonValue) -> None:
        """Append an entry to the session's store: any type but agent-session's own (session,
        message, custom_message), and JSON data."""
        ...


class RunContext(Protocol):
    """What a tool or hook handler is given first: what it may do while the run waits for it."""

    @property
    def store(self) -> ReadOnlySessionStore:
        """The session's entries, read-only."""
        ...

    def get(self, key: Key[T]) -> T:
        """What an extension provided under `key`."""
        ...

    @property
    def messages(self) -> Sequence[Message]:
        """The conversation so far, oldest first, including the run in progress up to this point."""
        ...

    def abort(self) -> None:
        """Stop the run before its next model call, and drop the queued prompts."""
        ...

    async def prompt(self, text: str) -> None:
        """Queue `text`: it runs after this run and the prompts before it. Returns at once."""
        ...

    def add_custom_message(self, custom_type: str, content: str) -> None:
        """Queue a custom message of a registered type; it enters once this run is over."""
        ...

    async def append_entry(self, type: str, data: JsonValue) -> None:
        """Append an entry to the session's store: any type but agent-session's own (session,
        message, custom_message), and JSON data. It lands among the run's messages."""
        ...


class HookContext(RunContext, Protocol):
    """What a hook handler is given first: a run context that also says which hook point it is."""

    @property
    def hook(self) -> str:
        """The hook point this emit is (before_run, before_tool_call or tool_result)."""
        ...


class ExtensionTool(Protocol):
    """A tool an extension registers: what the model sees, and a call on the run context and the
    model's arguments. Failures the model can act on are an output with is_error, never an exception."""

    @property
    def definition(self) -> ToolDefinition: ...

    async def __call__(self, context: RunContext, arguments: dict[str, JsonValue] | str, /) -> ToolOutput: ...


class HookHandler(Protocol):
    """Handles a hook point: returns a decision, or None to make no change."""

    async def __call__(self, context: HookContext, payload: Payload, /) -> Decision | None: ...


CommandHandler = Callable[..., Awaitable[Any]]
"""A command's handler: `async (context: ExtensionCommandContext, *args, **kwargs) -> result`."""


class ExtensionContext(Protocol):
    """What an extension registers what it brings on, during setup: tools, hook handlers, commands,
    custom message formatters and additions to the system message. It can also read the session's
    entries, so state an extension keeps as custom messages comes back on every resume."""

    @property
    def store(self) -> ReadOnlySessionStore:
        """The session's entries, read-only: on a new session, only its start."""
        ...

    def register_tool(self, tool: ExtensionTool) -> None:
        """Offer `tool` to the model. Its name must not be taken."""
        ...

    def on(self, hook: str, handler: HookHandler) -> None:
        """Run `handler` on each emit of `hook`, after the handlers registered before it."""
        ...

    def register_command(self, name: str, handler: CommandHandler) -> None:
        """Make `name` a command that runs `handler`. The name must not be taken."""
        ...

    def append_system_message(self, text: str) -> None:
        """Add `text` to the end of the session's system message, after a blank line. Empty or blank
        text adds nothing."""
        ...

    def set_model(self, model: Model) -> None:
        """Start the session on `model` instead of the host's. Only one extension may set it."""
        ...

    def register_formatter(self, custom_type: str, formatter: Formatter) -> None:
        """Make `formatter` what the model sees of custom messages of `custom_type`. One per type."""
        ...

    def provide(self, key: Key[T], value: T) -> None:
        """Offer `value` to the extensions after this one, and at runtime, under `key`. A key is
        provided once."""
        ...

    def get(self, key: Key[T]) -> T:
        """What an extension before this one provided under `key`."""
        ...

    def after_setup(self, callback: AfterSetup) -> None:
        """Call `callback` once every extension is set up, after those registered before it."""
        ...

    def on_close(self, callback: OnClose) -> None:
        """Call `callback` when the session closes (or fails to build), before those registered
        before it."""
        ...

    async def enter(self, context: AbstractAsyncContextManager[T]) -> T:
        """Enter `context` now and exit it when the session closes; returns what entering gave."""
        ...


class Extension(Protocol):
    """Registers what it brings on the context it is given. One extension may be called for many
    sessions (a preset's is: service.py's with_extensions), so it keeps per-session state inside
    the call, never on itself; one that doesn't goes in a preset as an extension_factory, which
    makes one for each session."""

    async def __call__(self, context: ExtensionContext, /) -> None: ...  # called by position: any name will do

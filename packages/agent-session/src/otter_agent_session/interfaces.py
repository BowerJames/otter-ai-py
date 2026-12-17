"""What a session is given besides agent-core's parts: the store its entries live in, and the
extensions that give it tools, hook handlers and commands.

A store holds one session. Which one is the store's own business (a file it was built for, the
entries in its config): agent_session only reads its entries and appends to them.

An extension is an async callable that agent_session calls once, in order, with an
ExtensionContext, before it builds the agent. It registers what it brings: tools the model may
call, handlers for the hook points the session emits (agent-core's `before_run`, agent-loop's
`before_tool_call` and `tool_result`; their payloads and decisions are described there), and
commands, and additions to the system message. Handlers of a hook run in the order they were
registered, and the first decision wins. Registering is only possible while extensions are being
set up: once agent_session returns, the session's tools, handlers, commands and system message are
fixed.

The system message is the session's own (agent_session's `system_message`), then each addition in
the order it was made, a blank line between each. It never changes while the session runs, so a
prompt cache keeps it, and no extension can see or change another's text.

A command is a name and an async handler whose first argument is an ExtensionCommandContext,
followed by the command's own arguments. `await session.command(name, *args, **kwargs)` calls
`handler(context, *args, **kwargs)` at once (it isn't queued like a prompt) and returns what the
handler returns; the context's `agent` is the session, so a command can prompt it, wait for it or
call other commands.
"""

from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from otter_agent_core.interfaces import Listener
from otter_agent_loop.interfaces import Tool
from otter_agent_session.conversation import SessionEntry
from otter_hooks.interfaces import Handler

__all__ = ["Agent", "CommandHandler", "Extension", "ExtensionCommandContext", "ExtensionContext", "SessionStore"]


class SessionStore(Protocol):
    """One session's entries, append-only."""

    async def entries(self) -> list[SessionEntry]:
        """Every entry, oldest first; empty for a session that hasn't started."""
        ...

    async def append(self, entry: SessionEntry) -> None:
        """Add `entry` at the end. Entries are never changed or removed."""
        ...


class Agent(Protocol):
    """The session, as a command handler sees it."""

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

    def commands(self) -> list[str]:
        """The names of the session's commands, in the order they were registered."""
        ...


class ExtensionCommandContext(Protocol):
    """What a command handler is given first."""

    @property
    def agent(self) -> Agent:
        """The session the command was called on."""
        ...


CommandHandler = Callable[..., Awaitable[Any]]
"""A command's handler: `async (context: ExtensionCommandContext, *args, **kwargs) -> result`."""


class ExtensionContext(Protocol):
    """What an extension registers its tools and hook handlers on."""

    def register_tool(self, tool: Tool) -> None:
        """Offer `tool` to the model. Its name must not be taken."""
        ...

    def on(self, hook: str, handler: Handler) -> None:
        """Run `handler` on each emit of `hook`, after the handlers registered before it."""
        ...

    def register_command(self, name: str, handler: CommandHandler) -> None:
        """Make `name` a command that runs `handler`. The name must not be taken."""
        ...

    def append_system_message(self, text: str) -> None:
        """Add `text` to the end of the session's system message, after a blank line. Empty or blank
        text adds nothing."""
        ...


class Extension(Protocol):
    """Registers what it brings on the context it is given."""

    async def __call__(self, context: ExtensionContext, /) -> None: ...  # called by position: any name will do

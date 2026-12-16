"""What a session is given besides agent-core's parts: the store its entries live in, and the
extensions that give it tools and hook handlers.

A store holds one session. Which one is the store's own business (a file it was built for, the
entries in its config): agent_session only reads its entries and appends to them.

An extension is an async callable that agent_session calls once, in order, with an
ExtensionContext, before it builds the agent. It registers what it brings: tools the model may
call, and handlers for the hook points the session emits (agent-core's `before_run`, agent-loop's
`before_tool_call` and `tool_result`; their payloads and decisions are described there). Handlers
of a hook run in the order they were registered, and the first decision wins. Registering is only
possible while extensions are being set up: once agent_session returns, the session's tools and
handlers are fixed.
"""

from typing import Protocol

from otter_agent_loop.interfaces import Tool
from otter_agent_session.conversation import SessionEntry
from otter_hooks.interfaces import Handler

__all__ = ["Extension", "ExtensionContext", "SessionStore"]


class SessionStore(Protocol):
    """One session's entries, append-only."""

    async def entries(self) -> list[SessionEntry]:
        """Every entry, oldest first; empty for a session that hasn't started."""
        ...

    async def append(self, entry: SessionEntry) -> None:
        """Add `entry` at the end. Entries are never changed or removed."""
        ...


class ExtensionContext(Protocol):
    """What an extension registers its tools and hook handlers on."""

    def register_tool(self, tool: Tool) -> None:
        """Offer `tool` to the model. Its name must not be taken."""
        ...

    def on(self, hook: str, handler: Handler) -> None:
        """Run `handler` on each emit of `hook`, after the handlers registered before it."""
        ...


class Extension(Protocol):
    """Registers what it brings on the context it is given."""

    async def __call__(self, context: ExtensionContext) -> None: ...

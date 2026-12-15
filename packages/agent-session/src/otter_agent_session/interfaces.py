"""What a session is given besides agent-core's parts: the store its entries live in.

A store holds one session. Which one is the store's own business (a file it was built for, the
entries in its config): agent_session only reads its entries and appends to them.
"""

from typing import Protocol

from otter_agent_session.conversation import SessionEntry

__all__ = ["SessionStore"]


class SessionStore(Protocol):
    """One session's entries, append-only."""

    async def entries(self) -> list[SessionEntry]:
        """Every entry, oldest first; empty for a session that hasn't started."""
        ...

    async def append(self, entry: SessionEntry) -> None:
        """Add `entry` at the end. Entries are never changed or removed."""
        ...

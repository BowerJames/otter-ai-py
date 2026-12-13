"""What the agent is given besides agent-loop's parts: listeners."""

from typing import Protocol

from pydantic import BaseModel

__all__ = ["Listener"]


class Listener(Protocol):
    """Receives every event the agent emits (an AgentEvent from events.py), in order, as it happens."""

    async def __call__(self, event: BaseModel) -> None: ...

"""What the hook bus is given: handlers, each an async callable on a hook's payload.

A hook point is named by whoever emits it (otter-tools' `before_tool_call`, say), and that
emitter decides what its payload holds and which decisions it accepts. The bus only carries
them: a payload is a JSON object, and a decision is a JSON object or None, meaning "no change".
"""

from typing import Protocol

from pydantic import JsonValue

__all__ = ["Decision", "Handler", "Payload"]

Payload = dict[str, JsonValue]
"""What a hook point passes to its handlers: a JSON object, defined by the emitter."""

Decision = dict[str, JsonValue]
"""A handler's answer: a JSON object whose shape the emitter defines."""


class Handler(Protocol):
    """Handles one hook point: returns a decision, or None to make no change."""

    async def __call__(self, payload: Payload) -> Decision | None: ...

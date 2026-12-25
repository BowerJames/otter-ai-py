"""A hook bus. Async and CLI-free.

A component given a hook bus emits its hook points on it: `await hooks.emit(name, payload)`.
The bus runs that hook's handlers one at a time, in the order given; the first handler to return
a decision (anything but None) ends the chain, and its decision is what `emit` returns. None
means every handler let it pass. What a payload holds and which decisions count is the emitter's
business: otter-tools documents the ones around a tool call.

    factory: otter_hooks:hook_bus
    config:
      handlers:
        before_tool_call: [!ref hooks:block_big_numbers:over-100]
        tool_result: [!ref hooks:label_result:sum]

A handler is any async callable taking the payload and returning a decision (a JSON object) or
None. A handler that raises stops the emit: the emitter can't know what was meant.
"""

from collections.abc import Mapping, Sequence
from typing import Annotated

from pydantic import Field

from otter_core.errors import OtterError
from otter_hooks.config import HookName
from otter_hooks.interfaces import Decision, Handler, Payload

__all__ = ["HookBus", "HookError", "hook_bus"]

class HookError(OtterError):
    """A hook bus can't be built as given."""


class HookBus:
    """Handlers per hook name, run in order when a hook point is emitted. Built by hook_bus."""

    def __init__(self, handlers: Mapping[str, Sequence[Handler]]) -> None:
        for hook, each in handlers.items():
            if not hook:
                raise HookError("a hook name must not be empty")
            for handler in each:
                if not callable(handler):
                    raise HookError(f"hook {hook!r}: a handler must be callable, not {type(handler).__name__}")
        self._handlers = {hook: list(each) for hook, each in handlers.items()}

    @property
    def hooks(self) -> list[str]:
        """The hook names that have handlers."""
        return [hook for hook, each in self._handlers.items() if each]

    async def emit(self, hook: str, payload: Payload) -> Decision | None:
        """Run `hook`'s handlers in order on `payload`: the first decision ends the chain and is
        returned; None if every handler returned None, or the hook has no handlers."""
        for handler in self._handlers.get(hook, ()):
            decision = await handler(payload)
            if decision is not None:
                return decision
        return None


def hook_bus(
    handlers: Annotated[
        dict[HookName, list[Handler]],
        Field(description="Handler components per hook name, run in this order; the first decision wins."),
    ] = {},  # noqa: B006  # validated into a fresh dict for each component
) -> HookBus:
    """A hook bus: the handlers to run when a hook point is emitted, by hook name."""
    return HookBus(handlers)


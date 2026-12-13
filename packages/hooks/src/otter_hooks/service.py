"""A hook bus, and handlers defined in config. Async and CLI-free.

A component given a hook bus emits its hook points on it: `await hooks.emit(name, payload)`.
The bus runs that hook's handlers one at a time, in the order given; the first handler to return
a decision (anything but None) ends the chain, and its decision is what `emit` returns. None
means every handler let it pass. What a payload holds and which decisions count is the emitter's
business: agent-loop documents its own hook points.

    component: otter_hooks:hook_bus
    config:
      handlers:
        before_tool_call: [!ref hooks:cel_handler:block-big-numbers]
        tool_result: [!ref hooks:cel_handler:label-result]

A CEL handler's body is a CEL (Common Expression Language) expression over `payload`; its value
is the decision, a map or null. CEL wants both branches of `? :` to have one type, so write the
null branch as `dyn(null)`:

    component: otter_hooks:cel_handler
    config:
      cel: >-
        payload.arguments.a > 100
        ? {"block": true, "reason": "numbers over 100 are not allowed"}
        : dyn(null)

A handler that fails (an expression that errors, or a value that isn't a map or null) raises: the
emitter can't know what was meant, so the run stops.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Annotated

from cel_expr_python import cel as cel_runtime
from pydantic import Field

from otter_core.errors import OtterError
from otter_hooks.config import HookName
from otter_hooks.interfaces import Decision, Handler, Payload

__all__ = ["CelHandler", "HookBus", "HookError", "cel_handler", "hook_bus"]

PAYLOAD = "payload"
_PAYLOAD_TYPE = cel_runtime.Type.Map(cel_runtime.Type("string"), cel_runtime.Type("dyn"))
_ENV = cel_runtime.NewEnv(variables={PAYLOAD: _PAYLOAD_TYPE})


class HookError(OtterError):
    """A hook bus or handler can't be built as given, or a handler failed."""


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


class CelHandler:
    """A handler whose body is a compiled CEL expression over `payload`. Built by cel_handler."""

    def __init__(self, expression: str) -> None:
        try:
            self._program = _ENV.compile(expression)
        except RuntimeError as exc:
            raise HookError(f"the CEL handler's expression doesn't compile: {exc}") from exc

    async def __call__(self, payload: Payload) -> Decision | None:
        """Evaluate the expression with `payload` bound: a map is the decision, null is None."""
        result = self._program.eval(data={PAYLOAD: payload})
        kind = result.type().name()
        if kind == "ERROR":
            raise HookError(f"the CEL handler failed: {str(result.plain_value())}")
        value = result.plain_value()
        if value is None:
            return None
        if not isinstance(value, dict):
            raise HookError(f"a CEL handler must give a map or null, not {kind.lower()}: {value!r}")
        decision: Decision = json.loads(json.dumps(value, default=str))
        return decision


def cel_handler(
    cel: Annotated[
        str,
        Field(
            description=(
                "A CEL expression over `payload`, the hook's payload; its value is the decision, a map, or"
                " null for no change (write it dyn(null) beside a map in `? :`)."
            )
        ),
    ],
) -> CelHandler:
    """A hook handler defined in config: a CEL expression as its body. The expression is compiled
    here, so one that doesn't compile fails the build."""
    return CelHandler(cel)

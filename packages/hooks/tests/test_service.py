import pytest

from otter_hooks.interfaces import Decision, Handler, Payload
from otter_hooks.service import CelHandler, HookBus, HookError, cel_handler, hook_bus

BLOCK_BIG = (
    'payload.arguments.a > 100 ? {"block": true, "reason": "numbers over 100 are not allowed"} : dyn(null)'
)


class Recorder:
    """A handler that keeps what it saw and answers with a fixed decision."""

    def __init__(self, decision: Decision | None) -> None:
        self.decision = decision
        self.seen: list[Payload] = []

    async def __call__(self, payload: Payload) -> Decision | None:
        self.seen.append(payload)
        return self.decision


# --- the bus ---------------------------------------------------------------------------------


async def test_handlers_run_in_order_until_one_decides() -> None:
    first, second, third = Recorder(None), Recorder({"block": True}), Recorder({"never": True})
    bus = hook_bus({"before_tool_call": [first, second, third]})

    assert await bus.emit("before_tool_call", {"name": "add"}) == {"block": True}
    assert first.seen == second.seen == [{"name": "add"}]
    assert third.seen == []  # the first decision ends the chain


async def test_no_decision_is_none() -> None:
    handler = Recorder(None)
    bus = hook_bus({"tool_result": [handler]})

    assert await bus.emit("tool_result", {"output": "11"}) is None
    assert await bus.emit("before_tool_call", {"name": "add"}) is None  # a hook with no handlers
    assert await hook_bus().emit("tool_result", {}) is None
    assert handler.seen == [{"output": "11"}]


def test_the_bus_lists_hooks_with_handlers() -> None:
    assert hook_bus({"a": [Recorder(None)], "b": []}).hooks == ["a"]


def test_handlers_must_be_callable() -> None:
    with pytest.raises(HookError, match="hook 'a': a handler must be callable, not str"):
        HookBus({"a": ["oops"]})  # type: ignore[list-item]  # checking the runtime guard


def test_hook_names_must_not_be_empty() -> None:
    with pytest.raises(HookError, match="a hook name must not be empty"):
        HookBus({"": []})


# --- CEL handlers ----------------------------------------------------------------------------


async def test_a_cel_handler_decides_or_lets_pass() -> None:
    handler = cel_handler(BLOCK_BIG)

    blocked = await handler({"name": "add", "arguments": {"a": 500, "b": 6}})
    assert blocked == {"block": True, "reason": "numbers over 100 are not allowed"}
    assert await handler({"name": "add", "arguments": {"a": 5, "b": 6}}) is None


async def test_a_cel_decision_is_plain_json() -> None:
    handler = cel_handler('{"output": "The sum is " + payload.output, "details": {"n": 1, "ok": true}}')

    decision = await handler({"output": "11"})
    assert decision == {"output": "The sum is 11", "details": {"n": 1, "ok": True}}


async def test_a_cel_handler_that_fails_raises() -> None:
    handler = cel_handler(BLOCK_BIG)

    with pytest.raises(HookError, match="the CEL handler failed: .*arguments"):
        await handler({"name": "add"})


async def test_a_cel_handler_must_give_a_map_or_null() -> None:
    with pytest.raises(HookError, match="must give a map or null, not string: 'no'"):
        await cel_handler('"no"')({})


def test_a_cel_expression_must_compile() -> None:
    with pytest.raises(HookError, match="the CEL handler's expression doesn't compile"):
        cel_handler("payload.a >")


def test_cel_handlers_are_handlers() -> None:
    handler: Handler = cel_handler("dyn(null)")  # mypy checks the Protocol fit
    assert isinstance(handler, CelHandler)

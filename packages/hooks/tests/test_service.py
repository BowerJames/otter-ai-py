import pytest

from otter_hooks.interfaces import Decision, Payload
from otter_hooks.service import HookBus, HookError, hook_bus

class Recorder:
    """A handler that keeps what it saw and answers with a fixed decision."""

    def __init__(self, decision: Decision | None) -> None:
        self.decision = decision
        self.seen: list[Payload] = []

    async def __call__(self, payload: Payload) -> Decision | None:
        self.seen.append(payload)
        return self.decision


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


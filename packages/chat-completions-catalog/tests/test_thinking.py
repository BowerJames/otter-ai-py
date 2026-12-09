import pytest

from otter_chat_completions_catalog.config import BudgetTokens, ThinkingSettings, ToggleSettings
from otter_chat_completions_catalog.service import ModelInfo, resolve_thinking

ZAI = ThinkingSettings(
    effort="reasoning_effort",
    toggle=ToggleSettings(enable={"thinking": {"type": "enabled"}}, disable={"thinking": {"type": "disabled"}}),
)
BUDGET = ThinkingSettings(
    toggle=ToggleSettings(enable={"thinking": {"type": "enabled"}}, disable={"thinking": {"type": "disabled"}}),
    budget_tokens={"thinking": {"type": "enabled", "budget_tokens": "${budget}"}},
)
BUDGETS = BudgetTokens()


def model(*options: dict[str, object], reasoning: bool = True) -> ModelInfo:
    return ModelInfo.model_validate({"id": "m", "reasoning": reasoning, "reasoning_options": list(options)})


GLM_54 = model({"type": "effort", "values": ["low", "high", "max"]})
GLM_52 = model({"type": "toggle"}, {"type": "effort", "values": ["high", "max"]})
GROK = model({"type": "effort", "values": ["none", "low", "medium", "high"]})
TOGGLE_ONLY = model({"type": "toggle"})
GEMINI = model({"type": "toggle"}, {"type": "budget_tokens", "min": 512, "max": 24576})


def applied(level: str, info: ModelInfo, settings: ThinkingSettings = ZAI) -> str | None:
    _, choice = resolve_thinking(level, info, settings, BUDGETS)  # type: ignore[arg-type]
    assert choice is not None
    return choice.applied


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        ("minimal", "reasoning_effort: low"),
        ("low", "reasoning_effort: low"),
        ("medium", "reasoning_effort: high"),  # equally near low and high: ties round up
        ("high", "reasoning_effort: high"),
        ("xhigh", "reasoning_effort: max"),
        ("max", "reasoning_effort: max"),
    ],
)
def test_nearest_effort(level: str, expected: str) -> None:
    assert applied(level, GLM_54) == expected


def test_none_uses_the_lowest_effort_when_thinking_cannot_be_turned_off() -> None:
    patch, choice = resolve_thinking("none", GLM_54, ZAI, BUDGETS)
    assert patch == {"reasoning_effort": "low"}
    assert choice is not None
    assert choice.notes == ["m can't turn thinking off; used the lowest effort"]


def test_effort_none_is_used_when_offered() -> None:
    assert applied("none", GROK) == "reasoning_effort: none"
    assert applied("minimal", GROK) == "reasoning_effort: low"  # none is never chosen for a level above it


def test_toggle_and_effort_together() -> None:
    patch, choice = resolve_thinking("low", GLM_52, ZAI, BUDGETS)
    assert patch == {"extra_body": {"thinking": {"type": "enabled"}}, "reasoning_effort": "high"}
    assert choice is not None and choice.applied == "toggle on + reasoning_effort: high"
    assert resolve_thinking("none", GLM_52, ZAI, BUDGETS)[0] == {"extra_body": {"thinking": {"type": "disabled"}}}


def test_toggle_only() -> None:
    assert applied("high", TOGGLE_ONLY) == "toggle on"
    assert applied("none", TOGGLE_ONLY) == "toggle off"


def test_budget_is_filled_in_and_clamped() -> None:
    patch, choice = resolve_thinking("medium", GEMINI, BUDGET, BUDGETS)
    assert patch == {"extra_body": {"thinking": {"type": "enabled", "budget_tokens": 8192}}}
    assert choice is not None and choice.applied == "toggle on + budget_tokens: 8192"

    patch, choice = resolve_thinking("max", GEMINI, BUDGET, BUDGETS)
    assert patch["extra_body"] == {"thinking": {"type": "enabled", "budget_tokens": 24576}}
    assert choice is not None and choice.notes == ["budget 65536 clamped to m's range"]

    assert applied("none", GEMINI, BUDGET) == "toggle off"


def test_budget_scale_comes_from_the_providers_file() -> None:
    patch, _ = resolve_thinking("low", GEMINI, BUDGET, BudgetTokens(low=4000))
    assert patch["extra_body"] == {"thinking": {"type": "enabled", "budget_tokens": 4000}}


def test_effort_can_be_sent_in_extra_body() -> None:
    settings = ThinkingSettings(effort={"reasoning": {"effort": "${effort}"}})
    patch, choice = resolve_thinking("high", GLM_54, settings, BUDGETS)
    assert patch == {"extra_body": {"reasoning": {"effort": "high"}}}
    assert choice is not None and choice.applied == "effort: high"


@pytest.mark.parametrize(
    ("info", "settings", "note"),
    [
        (model(reasoning=False), ZAI, "m does not reason; nothing sent"),
        (model(), ZAI, "models.dev lists no thinking options for m; nothing sent"),
        (GEMINI, ThinkingSettings(effort="reasoning_effort"), "the provider settings have no way to send toggle thinking"),
    ],
)
def test_nothing_sent_is_explained(info: ModelInfo, settings: ThinkingSettings, note: str) -> None:
    patch, choice = resolve_thinking("high", info, settings, BUDGETS)
    assert patch == {}
    assert choice is not None
    assert choice.applied is None
    assert note in choice.notes


def test_no_level_sends_nothing() -> None:
    assert resolve_thinking(None, GLM_54, ZAI, BUDGETS) == ({}, None)

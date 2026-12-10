from typing import Any

import pytest
from pydantic import JsonValue

from otter_model_catalog.config import BudgetTokens, ThinkingSettings, ToggleSettings
from otter_model_catalog.events import ThinkingChoice
from otter_model_catalog.service import ReasoningOption, resolve_thinking

CHAT = ThinkingSettings(
    effort={"reasoning_effort": "${effort}"},
    toggle=ToggleSettings(
        enable={"extra_body": {"thinking": {"type": "enabled"}}},
        disable={"extra_body": {"thinking": {"type": "disabled"}}},
    ),
)
ANTHROPIC = ThinkingSettings(
    effort={"thinking": {"type": "enabled", "budget_tokens": "${budget}"}},
    toggle=ToggleSettings(
        enable={"thinking": {"type": "enabled", "budget_tokens": "${budget}"}},
        disable={"thinking": {"type": "disabled"}},
    ),
    budget_tokens={"thinking": {"type": "enabled", "budget_tokens": "${budget}"}},
)

GLM_54: list[dict[str, Any]] = [{"type": "effort", "values": ["low", "high", "max"]}]
GLM_52: list[dict[str, Any]] = [{"type": "toggle"}, {"type": "effort", "values": ["high", "max"]}]
GROK: list[dict[str, Any]] = [{"type": "effort", "values": ["none", "low", "medium", "high"]}]
TOGGLE_ONLY: list[dict[str, Any]] = [{"type": "toggle"}]
GEMINI: list[dict[str, Any]] = [{"type": "toggle"}, {"type": "budget_tokens", "min": 512, "max": 24576}]


def resolve(
    level: Any,
    options: list[dict[str, Any]],
    settings: ThinkingSettings = CHAT,
    *,
    reasoning: bool = True,
    budgets: BudgetTokens | None = None,
    max_tokens: int | None = None,
) -> tuple[dict[str, JsonValue], ThinkingChoice | None]:
    return resolve_thinking(
        level,
        model_id="m",
        reasoning=reasoning,
        options=[ReasoningOption.model_validate(option) for option in options],
        settings=settings,
        budgets=budgets or BudgetTokens(),
        max_tokens=max_tokens,
    )


def applied(level: str, options: list[dict[str, Any]], settings: ThinkingSettings = CHAT) -> str | None:
    _, choice = resolve(level, options, settings)
    assert choice is not None
    return choice.applied


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        ("minimal", "effort: low"),
        ("low", "effort: low"),
        ("medium", "effort: high"),  # equally near low and high: ties round up
        ("high", "effort: high"),
        ("xhigh", "effort: max"),
        ("max", "effort: max"),
    ],
)
def test_nearest_effort(level: str, expected: str) -> None:
    assert applied(level, GLM_54) == expected


def test_effort_fills_its_placeholder() -> None:
    assert resolve("medium", GLM_54)[0] == {"reasoning_effort": "high"}


def test_none_uses_the_lowest_effort_when_thinking_cannot_be_turned_off() -> None:
    patch, choice = resolve("none", GLM_54)
    assert patch == {"reasoning_effort": "low"}
    assert choice is not None
    assert choice.notes == ["m can't turn thinking off; used the lowest effort"]


def test_effort_none_is_used_when_offered() -> None:
    assert applied("none", GROK) == "effort: none"
    assert applied("minimal", GROK) == "effort: low"  # none is never chosen for a level above it


def test_effort_is_preferred_to_a_toggle_and_none_turns_thinking_off() -> None:
    assert resolve("low", GLM_52) == ({"reasoning_effort": "high"}, ThinkingChoice(requested="low", applied="effort: high"))
    assert resolve("none", GLM_52)[0] == {"extra_body": {"thinking": {"type": "disabled"}}}


def test_toggle_only() -> None:
    assert applied("high", TOGGLE_ONLY) == "toggle on"
    assert applied("none", TOGGLE_ONLY) == "toggle off"


def test_budget_is_filled_in_and_clamped() -> None:
    patch, choice = resolve("medium", GEMINI, ANTHROPIC)
    assert patch == {"thinking": {"type": "enabled", "budget_tokens": 8192}}
    assert choice is not None and choice.applied == "budget_tokens: 8192"

    patch, choice = resolve("max", GEMINI, ANTHROPIC)
    assert patch == {"thinking": {"type": "enabled", "budget_tokens": 24576}}
    assert choice is not None and choice.notes == ["budget 65536 clamped to m's range"]

    assert applied("none", GEMINI, ANTHROPIC) == "toggle off"


def test_budget_stays_below_max_tokens() -> None:
    patch, choice = resolve("high", GEMINI, ANTHROPIC, max_tokens=4096)
    assert patch == {"thinking": {"type": "enabled", "budget_tokens": 4095}}
    assert choice is not None and choice.notes == ["budget 16384 lowered below max_tokens 4096"]


def test_any_patch_can_use_the_levels_budget() -> None:
    """Z.ai's Anthropic endpoint: effort levels become thinking on, with the level's budget."""
    patch, choice = resolve("low", GLM_54, ANTHROPIC)
    assert patch == {"thinking": {"type": "enabled", "budget_tokens": 2048}}
    assert choice is not None and choice.applied == "effort: low (budget 2048)"


def test_budget_scale_comes_from_the_catalog_file() -> None:
    patch, _ = resolve("low", GEMINI, ANTHROPIC, budgets=BudgetTokens(low=4000))
    assert patch == {"thinking": {"type": "enabled", "budget_tokens": 4000}}


@pytest.mark.parametrize(
    ("options", "settings", "reasoning", "note"),
    [
        (GLM_54, CHAT, False, "m does not reason; nothing sent"),
        ([], CHAT, True, "no thinking options are listed for m; nothing sent"),
        (GEMINI, ThinkingSettings(effort={"reasoning_effort": "${effort}"}), True,
         "the protocol settings have no way to send toggle thinking"),
    ],
)
def test_nothing_sent_is_explained(
    options: list[dict[str, Any]], settings: ThinkingSettings, reasoning: bool, note: str
) -> None:
    patch, choice = resolve("high", options, settings, reasoning=reasoning)
    assert patch == {}
    assert choice is not None
    assert choice.applied is None
    assert note in choice.notes


def test_no_level_sends_nothing() -> None:
    assert resolve(None, GLM_54) == ({}, None)

from otter_chat_completions.config import OWN_FIELDS, STANDARD, ChatDialect


def test_the_standard_reads_no_reasoning_and_writes_none_back() -> None:
    assert STANDARD.read_reasoning({"content": "x", "x_thoughts": "y", "reasoning": "z"}) is None
    assert STANDARD.write_reasoning("thought") == {}


def test_a_dialect_fills_only_the_points_it_gives() -> None:
    dialect = ChatDialect(write_reasoning=lambda text: {"reasoning": text})
    assert dialect.write_reasoning("t") == {"reasoning": "t"}
    assert dialect.read_reasoning({"reasoning": "t"}) is None  # still the standard's


def test_the_conversion_owns_the_conversation_fields() -> None:
    assert set(OWN_FIELDS) == {"messages", "tools", "stream"}

"""Unit tests for the deterministic conflict-resolution logic.

These run without any API key or network: _resolve_conflicts is pure. The
end-to-end behavior (including the LLM) is covered by eval/run_eval.py.

Usage:  uv run pytest
"""
from app.retrieval import Retrieved, _resolve_conflicts


def _doc(id: str, topic: str, date: str, score: float = 0.5) -> Retrieved:
    return Retrieved(id=id, last_updated=date, topic=topic, text="", score=score)


def test_keeps_only_newest_within_a_topic():
    hits = [
        _doc("PRICING-001", "pricing", "2024-01-15", score=0.62),
        _doc("PRICING-004", "pricing", "2025-03-02", score=0.61),
    ]
    resolved = _resolve_conflicts(hits)
    assert [d.id for d in resolved] == ["PRICING-004"]


def test_does_not_drop_unrelated_topics():
    # The trap a global newest-wins rule falls into: PRICING-004 is globally
    # newest, but REFUND-001 must survive because it is a different topic.
    hits = [
        _doc("PRICING-004", "pricing", "2025-03-02"),
        _doc("REFUND-001", "refund", "2025-01-10"),
        _doc("PRICING-001", "pricing", "2024-01-15"),
    ]
    resolved = _resolve_conflicts(hits)
    assert [d.id for d in resolved] == ["PRICING-004", "REFUND-001"]


def test_preserves_similarity_order_of_topics():
    # Topic order follows best-similarity first appearance, even when the
    # surviving doc for a topic arrived later in the ranking.
    hits = [
        _doc("PRICING-001", "pricing", "2024-01-15"),  # pricing ranks first...
        _doc("AUTH-001", "auth", "2025-02-01"),
        _doc("PRICING-004", "pricing", "2025-03-02"),  # ...but newest wins the slot
    ]
    resolved = _resolve_conflicts(hits)
    assert [d.id for d in resolved] == ["PRICING-004", "AUTH-001"]

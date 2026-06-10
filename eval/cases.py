"""The eval set: 6 cases — one per task requirement, plus one (case 6) that
proves conflict resolution is per-topic rather than global newest-wins.

Assertions are deterministic (substring / source-id / tool-trace), which is
reliable for a fixed 6-doc corpus at temperature 0. Case 4 asserts the
calculator's ARGUMENTS, not just that it ran: that proves the retrieve ->
conflict-resolve -> tool chain supplied the *current* pricing values, rather
than the model hardcoding stale ones or guessing the final number.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class EvalCase:
    name: str
    question: str
    # Each inner tuple is a set of alternatives; at least one must appear (case-insensitive).
    expect_in_answer: tuple[tuple[str, ...], ...] = ()
    forbid_in_answer: tuple[str, ...] = ()
    expect_sources: tuple[str, ...] = ()  # all must be present
    forbid_sources: tuple[str, ...] = ()
    expect_refusal: bool = False  # refusal wording + sources must be []
    expect_tool_args: dict | None = None  # calculate_overage must run with these args
    forbid_tool: bool = False  # the calculator must NOT run


CASES: list[EvalCase] = [
    EvalCase(
        name="conflict: current free-tier limit",
        question="How many free API calls do I get per month?",
        expect_in_answer=(("500",),),
        forbid_in_answer=("1,000", "1000", "0.002"),
        expect_sources=("PRICING-004",),
        forbid_sources=("PRICING-001",),
        forbid_tool=True,
    ),
    EvalCase(
        name="lookup: authentication",
        question="How do I authenticate my API requests?",
        expect_in_answer=(("Bearer",),),
        expect_sources=("AUTH-001",),
        forbid_tool=True,
    ),
    EvalCase(
        name="out-of-scope: Slack integration",
        question="Does Helio offer a Slack integration?",
        expect_refusal=True,
        forbid_tool=True,
    ),
    EvalCase(
        name="tool use: overage for 2000 calls",
        question=(
            "I'm on the free tier and made 2,000 calls this month, "
            "what's my overage cost?"
        ),
        expect_in_answer=(("6.00", "$6"),),
        expect_sources=("PRICING-004",),
        forbid_sources=("PRICING-001",),
        expect_tool_args={
            "calls_made": 2000,
            "free_limit": 500,
            "price_per_call": 0.004,
        },
    ),
    EvalCase(
        name="no over-refusal: mascot",
        question="What is the Helio mascot?",
        expect_in_answer=(("Sunny",),),
        expect_sources=("MISC-001",),
        forbid_tool=True,
    ),
    EvalCase(
        name="multi-topic: refund policy + current pricing (per-topic dedup)",
        question="What is your refund policy, and what is the current pricing?",
        expect_in_answer=(("14 days", "14-day"), ("500",), ("0.004",)),
        forbid_in_answer=("1,000", "1000", "0.002"),
        expect_sources=("REFUND-001", "PRICING-004"),
        forbid_sources=("PRICING-001",),
        forbid_tool=True,
    ),
]

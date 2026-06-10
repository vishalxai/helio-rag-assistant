"""The knowledge base as structured data.

Kept as first-class records (not regex-scraped text) so `topic` and
`last_updated` are proper fields the retrieval layer can reason over.
`topic` drives per-topic conflict resolution (see retrieval.py).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    id: str
    last_updated: str  # ISO date "YYYY-MM-DD"
    topic: str
    text: str


DOCUMENTS: list[Document] = [
    Document(
        id="PRICING-001",
        last_updated="2024-01-15",
        topic="pricing",
        text=(
            "Helio API — Free Tier: The free tier includes 1,000 API calls per "
            "month at no cost. Overage is billed at $0.002 per call."
        ),
    ),
    Document(
        id="PRICING-004",
        last_updated="2025-03-02",
        topic="pricing",
        text=(
            "Pricing update (effective April 2025): The free tier now includes "
            "500 API calls per month. Calls beyond the free allotment are billed "
            "at $0.004 per call. This pricing supersedes all earlier pricing."
        ),
    ),
    Document(
        id="REFUND-001",
        last_updated="2025-01-10",
        topic="refund",
        text=(
            "Refunds: Customers may request a refund within 14 days of a charge. "
            "Refunds apply only to subscription fees and are not available for "
            "usage-based overage charges."
        ),
    ),
    Document(
        id="REGION-001",
        last_updated="2024-11-20",
        topic="region",
        text=(
            "Supported regions: Helio API is available in US (us-east-1), EU "
            "(eu-west-1), and Asia-Pacific (ap-south-1). Data residency is "
            "guaranteed within the selected region."
        ),
    ),
    Document(
        id="AUTH-001",
        last_updated="2025-02-01",
        topic="auth",
        text=(
            "Authentication: All requests require an API key passed as "
            "'Authorization: Bearer <key>'. Keys can be rotated from the "
            "dashboard. Free-tier rate limit: 10 requests per second."
        ),
    ),
    Document(
        id="MISC-001",
        last_updated="2024-08-05",
        topic="misc",
        text=(
            'The Helio mascot is a small sun named "Sunny." Our office is in '
            "Bangalore and the team runs on filter coffee."
        ),
    ),
]

"""Retrieval + conflict resolution.

This is the heart of the assignment. Two complications are handled HERE, at
ranking time, rather than being left to the LLM:

  1. Conflicting / versioned info -> per-topic recency dedup.
  2. Out-of-scope detection -> similarity-score gate.

Doing this deterministically (instead of stuffing conflicting docs into the
prompt and hoping) makes correctness auditable and reproducible.
"""
from dataclasses import dataclass

from qdrant_client import QdrantClient

from app import config
from app.ingest import embed


@dataclass
class Retrieved:
    id: str
    last_updated: str  # ISO date "YYYY-MM-DD"
    topic: str
    text: str
    score: float


def _search(client: QdrantClient, query: str, top_k: int) -> list[Retrieved]:
    """Raw vector search -> Retrieved records, ordered by similarity score."""
    query_vector = embed([query])[0]
    # query_points is the current API; client.search is deprecated in qdrant-client 1.x
    hits = client.query_points(
        collection_name=config.COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
    ).points
    return [
        Retrieved(
            id=h.payload["id"],
            last_updated=h.payload["last_updated"],
            topic=h.payload["topic"],
            text=h.payload["text"],
            score=h.score,
        )
        for h in hits
    ]


def _resolve_conflicts(hits: list[Retrieved]) -> list[Retrieved]:
    """Per-topic recency dedup.

    Group retrieved hits by topic; within each topic keep only the most recently
    updated document. This deterministically removes the stale PRICING-001
    WITHOUT dropping unrelated topics -- a global "newest wins" rule would wrongly
    discard, say, REFUND-001 whenever a newer pricing doc ranks alongside it.

    ISO date strings sort lexicographically == chronologically, so max() works.
    Order of first appearance (i.e. best similarity) is preserved.
    """
    best_by_topic: dict[str, Retrieved] = {}
    order: list[str] = []
    for hit in hits:
        current = best_by_topic.get(hit.topic)
        if current is None:
            order.append(hit.topic)
            best_by_topic[hit.topic] = hit
        elif hit.last_updated > current.last_updated:
            best_by_topic[hit.topic] = hit
    return [best_by_topic[topic] for topic in order]


def retrieve(client: QdrantClient, query: str) -> tuple[list[Retrieved], bool]:
    """Retrieve context for a query.

    Returns (resolved_docs, in_scope). `in_scope` is False when the best
    similarity score is below SIMILARITY_THRESHOLD -- a cheap first-line
    out-of-scope gate. The agent's grounding prompt is the actual guarantee;
    this just lets us short-circuit obvious misses before an LLM call.
    """
    hits = _search(client, query, config.TOP_K)
    if not hits or hits[0].score < config.SIMILARITY_THRESHOLD:
        return [], False
    return _resolve_conflicts(hits), True

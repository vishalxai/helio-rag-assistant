"""Print top-1 similarity scores for in-scope vs out-of-scope probes.

Used once to choose SIMILARITY_THRESHOLD, and kept in the repo so the chosen
constant is reproducible evidence rather than a guess. Expected picture with
text-embedding-3-small: answerable questions land well above unrelated ones,
while near-miss out-of-scope questions (Slack) score in between — those are
deliberately left to the grounding prompt, not the gate.

Usage:  uv run python -m eval.calibrate_threshold
"""
from app import config
from app.ingest import build_client, ingest
from app.retrieval import _search

IN_SCOPE = [
    "How many free API calls do I get per month?",
    "How do I authenticate my API requests?",
    "What is the Helio mascot?",
    "What is your refund policy, and what is the current pricing?",
    "Which regions is the Helio API available in?",
    "I'm on the free tier and made 2,000 calls this month, what's my overage cost?",
]

OUT_OF_SCOPE = [
    "Does Helio offer a Slack integration?",  # near-miss: API-flavored wording
    "Do you have webhooks or a Zapier integration?",  # near-miss
    "What is the capital of France?",  # unrelated
    "How do I bake sourdough bread?",  # unrelated
    "asdf qwerty zxcv",  # gibberish
]


def main() -> None:
    client = build_client()
    ingest(client)

    print(f"current SIMILARITY_THRESHOLD = {config.SIMILARITY_THRESHOLD}\n")
    for label, probes in (("IN-SCOPE", IN_SCOPE), ("OUT-OF-SCOPE", OUT_OF_SCOPE)):
        print(label)
        for question in probes:
            hits = _search(client, question, top_k=1)
            top = hits[0]
            print(f"  {top.score:.3f}  [{top.id}]  {question}")
        print()


if __name__ == "__main__":
    main()

"""Central configuration. All secrets come from environment variables."""
import os

from dotenv import load_dotenv

load_dotenv()

# --- OpenAI ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIM = 1536  # text-embedding-3-small

# --- Qdrant ---
# ":memory:" runs an in-process instance (no Docker). Point QDRANT_URL at a
# server for production without touching the rest of the code.
QDRANT_URL = os.getenv("QDRANT_URL", ":memory:")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "helio_kb")

# --- Retrieval ---
TOP_K = 4
# Cosine-similarity floor below which we treat the corpus as having no answer.
# Calibrated with eval/calibrate_threshold.py: unrelated questions score
# <= ~0.09, answerable ones >= ~0.47. 0.20 catches obvious misses cheaply;
# near-misses (e.g. "Slack integration?", 0.458) are deliberately left to the
# grounding prompt. See DECISIONS.md.
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.20"))

# --- Agent ---
MAX_TOOL_ITERATIONS = 3
# 0 = reproducible eval runs; nothing in this task benefits from sampling diversity.
TEMPERATURE = 0

# Shared OpenAI client, created lazily so importing app modules (e.g. for the
# pure-logic unit tests) never requires a key, and a missing key fails with a
# clear message instead of an import-time stack trace.
_openai_client = None


def openai_client():
    global _openai_client
    if _openai_client is None:
        if not OPENAI_API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        from openai import OpenAI

        _openai_client = OpenAI(api_key=OPENAI_API_KEY)
    return _openai_client

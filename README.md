# Helio RAG Support Assistant

A small RAG-powered support assistant over the 6-document Helio knowledge base,
exposed as a FastAPI service. It answers grounded in the KB, resolves
stale-vs-current conflicts deterministically, refuses out-of-scope questions,
and calls a calculator tool (on its own initiative) for overage math.

Design rationale and tradeoffs: see [DECISIONS.md](DECISIONS.md).

## Architecture

```mermaid
flowchart TD
    C[Client] -- "POST /query" --> M["main.py<br/>FastAPI endpoint"]

    subgraph S["startup (lifespan, runs once)"]
        KB["kb.py<br/>6 docs: id, last_updated, topic, text"] --> I["ingest.py<br/>embed docs + upsert"]
        I --> Q[("Qdrant<br/>in-memory")]
    end

    M --> R["retrieval.py<br/>embed query, top-k = 4"]
    Q --> R
    R --> G{"top score >= 0.20?"}
    G -- "no: obvious miss,<br/>skip the LLM call" --> X["refusal<br/>'I don't know', sources = []"]
    G -- yes --> D["per-topic recency dedup<br/>(conflict resolution:<br/>stale PRICING-001 dropped,<br/>unrelated topics kept)"]
    D --> A["agent.py<br/>gpt-4o-mini, temperature 0,<br/>grounding prompt = backstop"]
    A -- "tool_choice = auto,<br/>args come from retrieved docs" --> T["calculate_overage<br/>(calls_made, free_limit, price_per_call)"]
    T --> A
    A --> P["answer + cited sources<br/>(intersected with retrieved ids)"]
    X --> O["JSON response:<br/>answer, sources, tool_calls trace"]
    P --> O
    O --> C
```

## Run

Requires [uv](https://docs.astral.sh/uv/) and an OpenAI API key.

```bash
cp .env.example .env   # then put your OPENAI_API_KEY in .env
uv run uvicorn app.main:app
```

That single command installs dependencies, ingests the KB into an in-memory
Qdrant at startup, and serves the API on http://127.0.0.1:8000.

```bash
curl -s -X POST http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question": "I made 2,000 calls this month on the free tier, what is my overage cost?"}'
```

```json
{
  "answer": "Your overage cost is $6.00.",
  "sources": ["PRICING-004"],
  "tool_calls": [
    {
      "name": "calculate_overage",
      "arguments": {"calls_made": 2000, "free_limit": 500, "price_per_call": 0.004},
      "result": {"billable_calls": 1500.0, "overage_cost_usd": 6.0}
    }
  ]
}
```

## Evaluate

```bash
uv run python -m eval.run_eval
```

Runs 6 cases through the real `POST /query` contract (FastAPI TestClient):
conflicting-version lookup, plain lookup, out-of-scope refusal, tool use
(asserting the calculator's *arguments*, not just the answer), an
answerable-trivia case that guards against over-refusal, and a multi-topic
case proving conflict resolution is per-topic rather than global newest-wins.
Exit code is non-zero on any failure.

Also available:

```bash
uv run pytest                                 # keyless unit tests for the conflict-resolution logic
uv run python -m eval.calibrate_threshold     # similarity-score evidence behind SIMILARITY_THRESHOLD
```

## Layout

```
app/
  main.py        FastAPI app; ingests KB at startup; POST /query
  kb.py          the 6 documents as structured records (id, last_updated, topic, text)
  ingest.py      embed + upsert into Qdrant (one chunk per doc)
  retrieval.py   vector search + per-topic recency dedup + out-of-scope score gate
  agent.py       grounding prompt, tool-use loop, calculate_overage
  config.py      env vars, models, thresholds
eval/
  cases.py       the 6 eval cases
  run_eval.py    eval harness (TestClient), pass/fail report
  calibrate_threshold.py
tests/
  test_retrieval.py
```

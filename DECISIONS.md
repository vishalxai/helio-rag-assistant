# DECISIONS.md

## Architecture at a glance

```
POST /query
   │
   ▼
retrieval.py ── embed query ── Qdrant top-k (k=4) ──┐
   │                                                │
   │  1. similarity gate (score < 0.20 → "I don't know", no LLM call)
   │  2. per-topic recency dedup (conflict resolution)
   ▼
agent.py ── gpt-4o-mini, temperature 0, tool_choice=auto
   │           grounding prompt = backstop, not primary mechanism
   │           may call calculate_overage(calls_made, free_limit, price_per_call)
   ▼
{"answer", "sources" (model-cited ∩ retrieved), "tool_calls" (full trace)}
```

The design principle throughout: **resolve correctness questions at ranking
time, deterministically, and use the LLM prompt only as a backstop.** Conflict
resolution and out-of-scope gating both live in `retrieval.py`, where they are
auditable and reproducible, instead of being outsourced to generation and hoped
for. No LangChain/LlamaIndex — at this size a framework hides exactly the
decisions this exercise asks me to defend.

## Key decisions and tradeoffs

### Chunking: one chunk per document

Each KB doc is 1–3 atomic sentences. Splitting would fracture facts like
"500 API calls … $0.004 per call" across chunks, break citation-by-id, and
break the conflict logic (which operates on whole documents with one
`last_updated` each). Only the content text is embedded; `id`, `last_updated`,
and `topic` ride along as Qdrant payload — used for ranking and citation, never
similarity. For a real corpus I'd move to recursive/semantic chunking with
overlap and propagate doc-level metadata to every chunk.

### Embedding / model choice

`text-embedding-3-small` + `gpt-4o-mini`: one API key, cheap, and strong
enough for short factual support text — calibration showed clean separation
(answerable questions score 0.47–0.82 against the corpus; unrelated ones
≤ 0.09), so a larger embedding model buys nothing here. `gpt-4o-mini` has
native function calling and handled every eval case at temperature 0
(reproducible runs); I'd escalate to a larger model only on observed quality
failures, not preemptively.

### Conflicting / versioned information (the central case)

The naive failure is real and I measured it: for the overage question, the
**top raw embedding hit is stale PRICING-001 (0.576), ranked above
PRICING-004**. "Whatever the embedding ranks highest" genuinely returns the
wrong pricing.

There's a second trap behind the obvious one: "keep the globally newest
retrieved doc" also fails. For "what's your refund policy and current
pricing?", the globally newest doc is PRICING-004 — a global newest-wins rule
silently drops REFUND-001. **Conflict resolution must be per-topic.**

So: every doc carries a `topic` (`pricing`, `refund`, `region`, `auth`,
`misc`). After retrieval, hits are grouped by topic and only the most recent
`last_updated` per topic survives. Stale PRICING-001 is deterministically
removed without touching unrelated topics. The system prompt keeps a backstop
rule ("prefer the most recently updated document; honor 'supersedes'
language") for conflicts the dedup can't see, but the prompt is the safety
net, not the mechanism. Eval case 6 (refund + pricing, must cite both
REFUND-001 and PRICING-004) exists specifically to prove the per-topic
property; a unit test (`tests/test_retrieval.py`) covers the same logic
without an API key.

Tradeoff: hand-tagged `topic` works for 6 documents. At scale this becomes a
canonical-key / clustering problem (or "supersedes" edges in a doc graph) —
the honest version of this feature is an ingestion-time pipeline, not a label.

### How and when the system refuses

Two layers, deliberately ordered:

1. **Generation-time grounding (the guarantee):** the model must answer only
   from provided context and otherwise reply "I don't know…". This is what
   actually refuses the Slack question.
2. **Similarity gate (a cost optimization):** if the top score is below 0.20,
   return "I don't know" without spending an LLM call.

The threshold was calibrated, not guessed (`eval/calibrate_threshold.py`):
unrelated questions ("capital of France?", gibberish) score ≤ 0.094, while the
hardest answerable question scores 0.473. But the near-miss out-of-scope
question — "Does Helio offer a Slack integration?" — scores **0.458**, only
0.015 below the lowest answerable score. That's the empirical proof that a
threshold alone cannot do refusal: any value that blocks Slack also blocks
legitimate questions. So the gate is set at 0.20 to catch only obvious misses,
and near-misses are refused by grounding. Refusals always return
`"sources": []` — a refusal that cites documents is incoherent for an API
client.

The flip side of refusal is over-refusal: the mascot question is answerable
(MISC-001) and an eval case asserts we answer it.

### Why Qdrant

Prior hands-on experience (faster debugging under a deadline beats a
marginally better tool I'd be learning), richer payload/filtering support than
Chroma if this grew, and an in-memory mode that makes the repo run with zero
infrastructure — no Docker, no service — while `QDRANT_URL` switches to a real
server without touching pipeline code. FAISS would have done the vector math
but leaves payload handling to me; Pinecone adds a second API key and a
network dependency to a take-home.

### Agentic tool use

`calculate_overage(calls_made, free_limit, price_per_call)` is pure
arithmetic. The pricing values are **not** hardcoded in the tool — RAG
supplies them from the conflict-resolved context, so the tool keeps working
when pricing changes again. `tool_choice="auto"` so the model genuinely
decides; the eval proves both directions (the calculator runs for the overage
question, and does not run for five non-math questions).

The eval asserts the **tool-call trace and its arguments**
(`calls_made=2000, free_limit=500, price_per_call=0.004`), not just "$6.00".
An answer-only check could pass if the model guessed the number or used the
calculator with stale hardcoded values; the argument assertion proves the
retrieve → conflict-resolve → tool chain ran end to end. The API response
exposes the same trace for auditability.

### Eval harness: custom, via the real API

Six deterministic cases (substring / source-id / tool-trace assertions) run
through FastAPI's TestClient — so what's tested is the actual `POST /query`
contract, not internal functions. Custom beats RAGAS/DeepEval here: with 6
fixed cases and temperature 0, exact assertions are stricter, faster, and
dependency-free, and "the right source id was cited" / "the tool ran with the
right args" are not metrics RAGAS gives me. At scale I'd add RAGAS-style
faithfulness / answer-relevancy / context-precision on a sampled set, plus an
LLM-as-judge for phrasing-sensitive cases.

Current result: **6/6 passing** (plus 3 keyless unit tests).

## Known failure modes, and what I'd harden with more time

- **`topic` is hand-assigned.** New docs need correct tags or conflict
  resolution silently degrades to nothing (two pricing docs tagged differently
  would both survive). Fix: ingestion-time topic assignment (classifier or
  clustering) + a CI check that no two same-topic docs survive dedup.
- **Recency is the only conflict signal.** A newer-but-wrong doc wins; explicit
  "supersedes PRICING-001" references are honored only by the prompt backstop,
  not parsed. Fix: parse supersedes references into graph edges and resolve
  from the graph first, dates second.
- **The similarity gate can't catch near-misses by design** (Slack at 0.458
  vs. answerable at 0.473). Refusal correctness rests on the grounding prompt,
  which is ultimately probabilistic. Fix: a post-generation faithfulness check
  (NLI or LLM-judge verifying every claim is entailed by the cited docs)
  before returning.
- **Citations are model-reported.** They're intersected with the retrieved set
  (the model can't cite a doc it never saw), but it could still under- or
  over-cite within that set. Same fix as above: entailment checking per claim.
- **One question per request; no conversation memory, no streaming, no rate
  limiting.** Fine for the exercise, first things to add for a real support
  surface.
- **In-memory Qdrant re-embeds the corpus at every startup.** Costless at 6
  docs; for a real corpus, ingestion becomes a separate idempotent job against
  a persistent server (the `QDRANT_URL` switch already exists).

## Where AI tools helped — and where I overrode them

AI tools (Claude) wrote most of the code from my architecture notes, drafted
the qdrant-client calls against the current (non-deprecated) API surface, and
were a genuinely useful design reviewer — the review pass added the
multi-topic eval case and the tool-argument assertions, both of which made
real properties of the system visible that my original eval missed.

Two places the AI's suggestion was wrong or suboptimal and I overrode it:

1. **Global newest-wins conflict resolution.** The first suggested approach to
   the versioning problem was "sort retrieved docs by `last_updated`, keep the
   newest." That passes the headline pricing case and silently fails
   multi-topic queries — for "refund policy and current pricing?" it drops
   REFUND-001 because PRICING-004 is globally newer. I made resolution
   per-topic instead; eval case 6 exists to pin exactly this behavior.
2. **Threshold-first refusal.** The initial proposal made the similarity
   threshold the primary out-of-scope mechanism with the prompt as garnish.
   Calibration proved that ordering wrong: the Slack question scores 0.458
   against API-flavored docs, inside the answerable band's margin of error
   (lowest answerable: 0.473). No threshold separates them reliably, so I
   inverted the design — grounding is the refusal mechanism, the threshold is
   a cost gate for obvious misses only (set to 0.20, where unrelated questions
   sit at ≤ 0.094).

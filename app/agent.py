"""Agent: grounded generation + tool-use loop.

Generation is the LAST line of defense, not the first. By the time the LLM sees
context, retrieval has already removed stale conflicting docs (per-topic recency
dedup) and gated obvious out-of-scope queries (similarity floor). The prompt's
grounding/recency rules are a backstop, not the primary mechanism.

The model's final message is structured JSON ({"answer", "sources"}) so the API
returns the citations the model actually relied on, not an echo of everything
retrieved. Cited ids are intersected with the retrieved set, so the model cannot
cite a document it was never shown.
"""
import json
from dataclasses import dataclass, field
from typing import Any

from qdrant_client import QdrantClient

from app import config
from app.retrieval import Retrieved, retrieve

REFUSAL = "I don't know — the Helio knowledge base does not cover that."

SYSTEM_PROMPT = f"""\
You are the Helio API support assistant. Answer the customer's question using ONLY \
the context documents provided in the user message.

Rules:
1. Ground every statement in the context documents. Never use outside knowledge.
2. If the context does not contain the information needed, set "answer" to exactly \
"{REFUSAL}" and "sources" to [].
3. If documents conflict, prefer the most recently updated one (each document shows \
its last_updated date) and honor explicit "supersedes" language.
4. For any usage/overage cost calculation, call the calculate_overage tool with \
values taken from the context documents. Never do the arithmetic yourself.
5. Reply with a JSON object: {{"answer": "<concise answer>", "sources": [<ids of \
the context documents the answer actually relies on>]}}.
"""


def calculate_overage(
    calls_made: float, free_limit: float, price_per_call: float
) -> dict[str, float]:
    """Deterministic overage arithmetic. The values come from RAG, not from code:
    hardcoding free_limit/price here would silently go stale when pricing changes."""
    billable = max(0.0, calls_made - free_limit)
    return {
        "billable_calls": billable,
        "overage_cost_usd": round(billable * price_per_call, 6),
    }


_TOOL_FUNCTIONS = {"calculate_overage": calculate_overage}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate_overage",
            "description": (
                "Compute a usage overage cost: max(0, calls_made - free_limit) "
                "* price_per_call. Use this for ANY overage/billing arithmetic."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "calls_made": {
                        "type": "number",
                        "description": "API calls the customer made this month",
                    },
                    "free_limit": {
                        "type": "number",
                        "description": "Free-tier monthly call allotment, taken from the context documents",
                    },
                    "price_per_call": {
                        "type": "number",
                        "description": "Overage price per call in USD, taken from the context documents",
                    },
                },
                "required": ["calls_made", "free_limit", "price_per_call"],
            },
        },
    }
]


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


@dataclass
class AgentResult:
    answer: str
    sources: list[str]
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


def _format_context(docs: list[Retrieved]) -> str:
    return "\n\n".join(
        f"[{d.id}] (last_updated: {d.last_updated})\n{d.text}" for d in docs
    )


def _parse_final(
    content: str | None, docs: list[Retrieved], trace: list[ToolCallRecord]
) -> AgentResult:
    retrieved_ids = {d.id for d in docs}
    try:
        payload = json.loads(content or "")
        answer = str(payload.get("answer", "")).strip() or REFUSAL
        cited = [s for s in payload.get("sources", []) if s in retrieved_ids]
    except (json.JSONDecodeError, TypeError):
        # Model broke the JSON contract; surface its text but claim no citations.
        answer, cited = (content or REFUSAL).strip(), []
    if answer.startswith("I don't know"):
        cited = []  # a refusal that cites documents is incoherent for an API client
    return AgentResult(answer=answer, sources=cited, tool_calls=trace)


def answer_query(qdrant: QdrantClient, question: str) -> AgentResult:
    """Retrieve -> (maybe) tool calls -> grounded answer with citations."""
    docs, in_scope = retrieve(qdrant, question)
    if not in_scope:
        return AgentResult(answer=REFUSAL, sources=[])

    messages: list[Any] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Context documents:\n\n{_format_context(docs)}\n\n"
                f"Question: {question}"
            ),
        },
    ]
    trace: list[ToolCallRecord] = []

    for _ in range(config.MAX_TOOL_ITERATIONS):
        response = config.openai_client().chat.completions.create(
            model=config.LLM_MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",  # the model decides for itself when the tool is needed
            temperature=config.TEMPERATURE,
            response_format={"type": "json_object"},
        )
        msg = response.choices[0].message
        if not msg.tool_calls:
            return _parse_final(msg.content, docs, trace)

        messages.append(msg)
        for call in msg.tool_calls:
            fn = _TOOL_FUNCTIONS.get(call.function.name)
            args = json.loads(call.function.arguments)
            result = (
                fn(**args) if fn else {"error": f"unknown tool {call.function.name}"}
            )
            trace.append(ToolCallRecord(call.function.name, args, result))
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result),
                }
            )

    # Iteration cap reached without a final answer: refuse rather than guess.
    return AgentResult(answer=REFUSAL, sources=[], tool_calls=trace)

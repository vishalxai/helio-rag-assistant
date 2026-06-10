"""Run the eval set against the real FastAPI app.

Uses FastAPI's TestClient so every case exercises the actual POST /query
contract (lifespan ingestion included) without needing a second process.

Usage:  uv run python -m eval.run_eval
Exit code is non-zero if any case fails.
"""
import sys

from fastapi.testclient import TestClient

from app.main import app
from eval.cases import CASES, EvalCase


def _check(case: EvalCase, body: dict) -> list[str]:
    errors: list[str] = []
    answer: str = body["answer"]
    sources: list[str] = body["sources"]
    tool_calls: list[dict] = body["tool_calls"]
    lowered = answer.lower()

    for alternatives in case.expect_in_answer:
        if not any(alt.lower() in lowered for alt in alternatives):
            errors.append(f"answer lacks any of {alternatives}: {answer!r}")
    for bad in case.forbid_in_answer:
        if bad.lower() in lowered:
            errors.append(f"answer contains forbidden {bad!r}: {answer!r}")

    if case.expect_refusal:
        if "don't know" not in lowered and "do not know" not in lowered:
            errors.append(f"expected a refusal, got: {answer!r}")
        if sources:
            errors.append(f"refusal must have empty sources, got {sources}")

    for src in case.expect_sources:
        if src not in sources:
            errors.append(f"missing source {src} (got {sources})")
    for src in case.forbid_sources:
        if src in sources:
            errors.append(f"stale source {src} cited (got {sources})")

    calculator_calls = [t for t in tool_calls if t["name"] == "calculate_overage"]
    if case.forbid_tool and calculator_calls:
        errors.append(f"calculator ran on a non-math question: {calculator_calls}")
    if case.expect_tool_args is not None:
        if not calculator_calls:
            errors.append("calculator was never invoked (answer may be a guess)")
        else:
            got = calculator_calls[0]["arguments"]
            for key, want in case.expect_tool_args.items():
                if key not in got or abs(float(got[key]) - want) > 1e-9:
                    errors.append(
                        f"tool arg {key}: want {want}, got {got.get(key)!r} "
                        "(RAG did not supply current values?)"
                    )
    return errors


def main() -> int:
    failures = 0
    print(f"Running {len(CASES)} eval cases against POST /query ...\n")
    with TestClient(app) as client:  # context manager triggers lifespan ingestion
        for case in CASES:
            response = client.post("/query", json={"question": case.question})
            if response.status_code != 200:
                print(f"FAIL  {case.name}: HTTP {response.status_code}")
                failures += 1
                continue
            errors = _check(case, response.json())
            status = "FAIL" if errors else "PASS"
            failures += bool(errors)
            print(f"{status}  {case.name}")
            print(f"      Q: {case.question}")
            print(f"      A: {response.json()['answer']}")
            print(f"      sources: {response.json()['sources']}")
            for err in errors:
                print(f"      !! {err}")
            print()

    print(f"{len(CASES) - failures}/{len(CASES)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

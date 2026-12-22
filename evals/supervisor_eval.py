"""Supervisor-only evaluation: is each question routed correctly, with the right fee details?

Unlike ``run_eval.py`` this calls only the configured intent detector, so no specialist, MCP server
or database is involved. Scoring is a plain comparison with the dataset labels (no LLM judge):

* intent: the route matches ``expected_intent``.
* board, standard, academic_year: the fee lookup matches ``expected_tool_arguments``. Scored on
  finance and mixed cases; a wrong route also counts as a wrong field.
* asked_fields: the question to the user names exactly the missing or invalid fields.

Run with Ollama up (no PostgreSQL needed):
  python evals/supervisor_eval.py
  python evals/supervisor_eval.py --case-id FIN-010 --case-id MIX-001 --json report.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from support_agents.agents.supervisor import IntentDetectionError, create_intent_detector
from support_agents.schemas import Intent, IntentDecision
from support_agents.settings import get_settings

DATASET = Path(__file__).parent / "datasets" / "support_eval.jsonl"
FEE_FIELDS = ("board", "standard", "academic_year")
CHECKS = ("intent", *FEE_FIELDS, "asked_fields")
ASKED_FIELD_PATTERNS = {
    "board": re.compile(r"\bboard\b", re.IGNORECASE),
    "standard": re.compile(r"\b(?:standard|class)\b", re.IGNORECASE),
    "academic_year": re.compile(r"\byear\b", re.IGNORECASE),
}


def load_cases(dataset: Path = DATASET) -> list[dict[str, Any]]:
    lines = dataset.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def normalize(value: object) -> str:
    """Ignore letter case and extra spaces, so "demo-cbse" equals "DEMO-CBSE"."""
    return " ".join(str(value or "").split()).casefold()


def asked_fields(question: str | None) -> list[str]:
    text = question or ""
    return [name for name, pattern in ASKED_FIELD_PATTERNS.items() if pattern.search(text)]


def score(case: dict[str, Any], decision: IntentDecision | None) -> dict[str, dict[str, Any]]:
    """Compare one decision with its labels. ``None`` means the detector failed: all checks fail."""
    expected_intent = case["expected_intent"]
    pairs: dict[str, tuple[Any, Any]] = {
        "intent": (expected_intent, decision.intent.value if decision else None)
    }
    if expected_intent in {Intent.FINANCE, Intent.BOTH}:
        arguments = case.get("expected_tool_arguments") or {}
        lookup = decision.fee_lookup if decision else None
        for name in FEE_FIELDS:
            if name in arguments:
                pairs[name] = (arguments[name], getattr(lookup, name, None))
    if expected_intent == Intent.CLARIFICATION:
        fields = (case.get("expected_clarification") or {}).get("fields")
        if fields:
            asked = asked_fields(decision.clarification_question) if decision else []
            pairs["asked_fields"] = (sorted(fields), sorted(asked))
    return {
        name: {
            "expected": expected,
            "actual": actual,
            "correct": normalize(expected) == normalize(actual),
        }
        for name, (expected, actual) in pairs.items()
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    accuracy = {}
    for name in CHECKS:
        values = [r["checks"][name]["correct"] for r in results if name in r["checks"]]
        if values:
            accuracy[name] = {
                "correct": sum(values),
                "total": len(values),
                "accuracy": round(sum(values) / len(values), 3),
            }
    totals: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    for result in results:
        check = result["checks"]["intent"]
        totals[check["expected"]] += 1
        correct[check["expected"]] += check["correct"]
    return {
        "cases": len(results),
        "errors": sum(r["error"] is not None for r in results),
        "all_checks_correct": sum(
            all(check["correct"] for check in r["checks"].values()) for r in results
        ),
        "accuracy": accuracy,
        "intent_recall": {
            intent: {"correct": correct[intent], "total": total}
            for intent, total in sorted(totals.items())
        },
        "mean_latency_ms": round(sum(r["latency_ms"] for r in results) / len(results), 1),
    }


async def evaluate(cases: list[dict[str, Any]], concurrency: int = 1) -> list[dict[str, Any]]:
    """Run the cases, at most ``concurrency`` at a time; results keep the dataset order."""
    detector = create_intent_detector()
    slots = asyncio.Semaphore(concurrency)

    async def run_case(case: dict[str, Any]) -> dict[str, Any]:
        decision, error = None, None
        async with slots:
            started = time.perf_counter()
            try:
                decision = await detector.detect(case["user_input"])
            except IntentDetectionError as failure:
                error = str(failure)
            latency_ms = round((time.perf_counter() - started) * 1000, 1)
        return {
            "id": case["id"],
            "query": case["user_input"],
            "checks": score(case, decision),
            "decision": decision.model_dump(mode="json") if decision else None,
            "error": error,
            "latency_ms": latency_ms,
        }

    return await asyncio.gather(*(run_case(case) for case in cases))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DATASET, help="JSONL eval cases")
    parser.add_argument("--case-id", action="append", help="run a selected case; repeatable")
    parser.add_argument("--concurrency", type=int, default=1, help="questions to run at once")
    parser.add_argument("--json", type=Path, help="write the full report to this file")
    args = parser.parse_args()

    cases = load_cases(args.dataset)
    if args.case_id:
        unknown = set(args.case_id) - {case["id"] for case in cases}
        if unknown:
            parser.error(f"Unknown case ID(s): {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case["id"] in args.case_id]
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if not cases:
        parser.error("No evaluation cases selected")

    results = asyncio.run(evaluate(cases, args.concurrency))
    summary = summarize(results)
    settings = get_settings()
    model = (
        settings.supervisor_ollama_model
        if settings.supervisor_provider == "ollama"
        else settings.supervisor_bedrock_model_id
    )

    for result in results:
        wrong = {name: c for name, c in result["checks"].items() if not c["correct"]}
        if not wrong:
            continue  # only list cases that were not perfect
        print(f"FAIL {result['id']}: {result['query']}")
        if result["error"]:
            print(f"     error: {result['error']}")
            continue
        for name, check in wrong.items():
            print(f"     {name}: got={check['actual']!r} want={check['expected']!r}")

    print(f"\nmodel: {settings.supervisor_provider}/{model}")
    print(f"{'check':<15} {'correct':>8} {'accuracy':>9}")
    for name, item in summary["accuracy"].items():
        print(f"{name:<15} {item['correct']:>4}/{item['total']:<3} {item['accuracy']:>9}")
    print("\nby expected intent:")
    for intent, item in summary["intent_recall"].items():
        print(f"{intent:<15} {item['correct']:>4}/{item['total']}")
    print(
        f"\nfully correct: {summary['all_checks_correct']}/{summary['cases']}, "
        f"errors: {summary['errors']}, {summary['mean_latency_ms']} ms/question"
    )
    if args.json:
        report = {
            "provider": settings.supervisor_provider,
            "model": model,
            "summary": summary,
            "results": results,
        }
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

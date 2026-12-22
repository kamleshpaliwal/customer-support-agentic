"""Scoring rules of evals/supervisor_eval.py (no model calls)."""

import importlib.util
from pathlib import Path

from support_agents.schemas import FeeLookupRequest, Intent, IntentDecision

_PATH = Path(__file__).parents[2] / "evals" / "supervisor_eval.py"
_SPEC = importlib.util.spec_from_file_location("supervisor_eval", _PATH)
supervisor_eval = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(supervisor_eval)

FEE_CASE = {
    "expected_intent": "finance",
    "expected_tool_arguments": {
        "board": "DEMO-CBSE",
        "standard": "Class 1",
        "academic_year": "2026-2027",
    },
}
CLARIFY_CASE = {
    "expected_intent": "clarification",
    "expected_clarification": {"fields": ["board", "academic_year"]},
}


def _correct(case, decision):
    return {name: c["correct"] for name, c in supervisor_eval.score(case, decision).items()}


def _fees(board):
    return IntentDecision(
        intent=Intent.FINANCE,
        rationale="",
        fee_lookup=FeeLookupRequest(board=board, standard="1", academic_year="2026-2027"),
    )


def _ask(question):
    return IntentDecision(
        intent=Intent.CLARIFICATION, rationale="", clarification_question=question
    )


def test_fee_fields_ignore_case_but_not_a_different_board():
    assert all(_correct(FEE_CASE, _fees("demo-cbse")).values())
    assert _correct(FEE_CASE, _fees("CBSE")) == {
        "intent": True,
        "board": False,
        "standard": True,
        "academic_year": True,
    }


def test_wrong_route_and_detector_failure_fail_every_check():
    assert not any(_correct(FEE_CASE, _ask("Which board?")).values())
    assert not any(_correct(FEE_CASE, None).values())
    assert not any(_correct(CLARIFY_CASE, None).values())


def test_clarification_must_ask_for_exactly_the_missing_fields():
    both = _ask("Please provide the education board, academic year for the fee lookup.")
    extra = _ask("Please provide the education board, standard or class, academic year.")
    assert _correct(CLARIFY_CASE, both)["asked_fields"]
    assert not _correct(CLARIFY_CASE, extra)["asked_fields"]


def test_academic_arguments_are_not_scored():
    case = {"expected_intent": "academic", "expected_tool_arguments": {"standard": "Standard 1"}}
    decision = IntentDecision(intent=Intent.ACADEMIC, rationale="")
    assert _correct(case, decision) == {"intent": True}

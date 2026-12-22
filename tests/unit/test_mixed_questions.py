"""One question that asks about fees and academics gets both answers."""

from __future__ import annotations

import asyncio

import pytest
from langgraph.types import Command

from support_agents.agents.supervisor import _RoutingExtraction, _to_intent_decision
from support_agents.graph import GraphDependencies, build_support_graph
from support_agents.limits import ServiceBusyError
from support_agents.schemas import (
    Evidence,
    FeeLookupRequest,
    Intent,
    IntentDecision,
    SpecialistResult,
    with_class,
)

QUESTION = "What are the DEMO-CBSE Class 8 fees for 2026-2027, and what is taught in science?"
SCIENCE = "What is taught in Class 8 science?"
LOOKUP = FeeLookupRequest(board="DEMO-CBSE", standard="Class 8", academic_year="2026-2027")

# ---------- supervisor validation


def extraction(**overrides) -> _RoutingExtraction:
    values = {
        "intent": "both",
        "board": "DEMO-CBSE",
        "standard": "Class 8",
        "academic_year": "2026-2027",
        "academic_query": SCIENCE,
        "clarification_question": "",
    }
    return _RoutingExtraction(**{**values, **overrides})


def test_complete_mixed_question_keeps_both_parts() -> None:
    decision = _to_intent_decision(extraction(), QUESTION)
    assert decision.intent is Intent.BOTH
    assert decision.fee_lookup == LOOKUP
    assert decision.academic_query == SCIENCE


def test_missing_fee_details_are_asked_for_without_losing_the_academic_part() -> None:
    decision = _to_intent_decision(extraction(board=""), QUESTION)
    assert decision.intent is Intent.CLARIFICATION
    assert "board" in (decision.clarification_question or "")
    assert decision.academic_query == SCIENCE


def test_an_empty_academic_part_means_a_fee_question() -> None:
    decision = _to_intent_decision(extraction(academic_query=" "), QUESTION)
    assert decision.intent is Intent.FINANCE
    assert decision.academic_query is None


def test_single_topic_questions_have_no_academic_part() -> None:
    for intent in ("finance", "academic"):
        assert _to_intent_decision(extraction(intent=intent), QUESTION).academic_query is None


def test_repeating_the_whole_question_is_not_a_second_question() -> None:
    query = "What is the total fee for DEMO-CBSE Class 8 including books in 2026-2027?"
    decision = _to_intent_decision(extraction(academic_query=query.rstrip("?")), query)
    assert decision.intent is Intent.FINANCE
    assert decision.academic_query is None


@pytest.mark.parametrize(
    ("query", "listing"),
    [
        ("What are the Class 8 fees?", False),
        ("What are the Class 8 fees for academic year 2026-2027?", False),
        ("Which fees are charged annually for Class 8?", True),
        ("Which Class 8 fees are due every year?", True),
        ("Which Class 8 fees are paid monthly?", True),
        ("Which Class 8 fees are one-time?", True),
    ],
)
def test_a_billing_frequency_must_be_stated(query: str, listing: bool) -> None:
    decision = _to_intent_decision(
        extraction(intent="finance", board="", billing_frequency="annual"), query
    )
    assert (decision.fee_listing is not None) is listing
    assert (decision.intent is Intent.CLARIFICATION) is not listing


@pytest.mark.parametrize(
    ("query", "standard", "expected"),
    [
        ("What is in the science syllabus?", "Class 8", "What is in the science syllabus? (Class 8)"),
        ("What is in the science syllabus?", "8", "What is in the science syllabus? (Class 8)"),
        ("What is in the grade 9 syllabus?", "Class 8", "What is in the grade 9 syllabus?"),
        ("What is in the 8th syllabus?", "Class 8", "What is in the 8th syllabus?"),
        ("What is in the science syllabus?", "", "What is in the science syllabus?"),
    ],
)
def test_class_is_added_only_when_missing(query: str, standard: str, expected: str) -> None:
    assert with_class(query, standard) == expected


# ---------- the whole graph


class Detector:
    def __init__(self, *decisions: IntentDecision) -> None:
        self.decisions = list(decisions)

    async def detect(self, query: str) -> IntentDecision:
        return self.decisions.pop(0)


class Specialist:
    def __init__(self, name: str, log: list, *results: SpecialistResult | Exception) -> None:
        self.name, self.log, self.results = name, log, list(results)

    async def respond(self, query: str, **kwargs) -> SpecialistResult:
        self.log.append((self.name, query, kwargs.get("fee_lookup")))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class Responder:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def render(self, query: str, result: SpecialistResult) -> str:
        self.calls.append(query)
        return f"rendered {result.answer}"


FEES = SpecialistResult(
    specialist="finance",
    answer="fees",
    evidence=[Evidence(source="MCP get_fees", detail="x")],
    limitations=["fee note"],
)
TOPICS = SpecialistResult(
    specialist="academic",
    answer="topics",
    evidence=[Evidence(source="guide.pdf", detail="y")],
    limitations=["guide note"],
)
CHOOSE_BOARD = SpecialistResult(
    specialist="finance",
    answer="Which board?",
    needs_follow_up=True,
    follow_up_options=["DEMO-CBSE"],
)
BOTH = IntentDecision(
    intent=Intent.BOTH, rationale="x", fee_lookup=LOOKUP, academic_query=SCIENCE
)
CONFIG = {"configurable": {"thread_id": "mixed"}}


def build(decisions, finance, academic):
    log: list = []
    responder = Responder()
    graph = build_support_graph(
        GraphDependencies(
            Detector(*decisions),
            Specialist("finance", log, *finance),
            Specialist("academic", log, *academic),
            responder,
        )
    )
    return graph, log, responder


def ask(graph):
    return asyncio.run(graph.ainvoke({"query": QUESTION, "user_id": "u"}, config=CONFIG))


def reply(graph, answer: str):
    return asyncio.run(graph.ainvoke(Command(resume=answer), config=CONFIG))


def test_both_specialists_run_in_order_and_answers_are_joined() -> None:
    graph, log, responder = build([BOTH], [FEES], [TOPICS])
    result = ask(graph)
    assert log == [("finance", QUESTION, LOOKUP), ("academic", SCIENCE, None)]
    assert result["answer"] == "Fees\nrendered fees\n\nAcademics\nrendered topics"
    assert result["limitations"] == ["fee note", "guide note"]
    assert result["intent"] == Intent.BOTH
    assert responder.calls == [QUESTION, SCIENCE]


@pytest.mark.parametrize("second_intent", [Intent.FINANCE, Intent.BOTH])
def test_academic_part_survives_a_pause_for_fee_details(second_intent: Intent) -> None:
    pause = IntentDecision(
        intent=Intent.CLARIFICATION,
        rationale="x",
        clarification_question="Which board and class?",
        academic_query="What is taught in science?",
    )
    # After the reply the model may see only the fee question.
    resumed = IntentDecision(
        intent=second_intent,
        rationale="x",
        fee_lookup=LOOKUP,
        academic_query=SCIENCE if second_intent is Intent.BOTH else None,
    )
    graph, log, _ = build([pause, resumed], [FEES], [TOPICS])
    first = ask(graph)
    assert first["__interrupt__"][0].value["question"] == "Which board and class?"
    assert log == []
    assert "rendered topics" in reply(graph, "DEMO-CBSE Class 8")["answer"]
    assert "Class 8" in log[1][1]


def test_academic_part_survives_two_pauses() -> None:
    def pause(academic_query):
        return IntentDecision(
            intent=Intent.CLARIFICATION,
            rationale="x",
            clarification_question="?",
            academic_query=academic_query,
        )

    resumed = IntentDecision(intent=Intent.FINANCE, rationale="x", fee_lookup=LOOKUP)
    graph, log, _ = build([pause(SCIENCE), pause(None), resumed], [FEES], [TOPICS])
    ask(graph)
    reply(graph, "DEMO-CBSE")
    assert "rendered topics" in reply(graph, "2026-2027")["answer"]


def test_choosing_a_board_continues_to_both_answers() -> None:
    graph, log, _ = build([BOTH], [CHOOSE_BOARD, FEES], [TOPICS])
    assert ask(graph)["__interrupt__"][0].value["options"] == ["DEMO-CBSE"]
    result = reply(graph, "DEMO-CBSE")
    assert result["answer"] == "Fees\nrendered fees\n\nAcademics\nrendered topics"
    assert [name for name, *_ in log] == ["finance", "finance", "academic"]


def test_cancelling_the_board_still_answers_the_academic_part() -> None:
    graph, _, _ = build([BOTH], [CHOOSE_BOARD], [TOPICS])
    ask(graph)
    answer = reply(graph, "no")["answer"]
    assert "I cancelled the lookup" in answer
    assert "rendered topics" in answer


def test_a_missing_fee_record_does_not_hide_the_academic_answer() -> None:
    nothing = SpecialistResult(specialist="finance", answer="No fee record was found.")
    graph, _, responder = build([BOTH], [nothing], [TOPICS])
    assert ask(graph)["answer"] == (
        "Fees\nNo fee record was found.\n\nAcademics\nrendered topics"
    )
    assert responder.calls == [SCIENCE]  # a plain message is not reworded


def test_fees_are_kept_when_the_academic_model_is_unavailable() -> None:
    graph, _, _ = build([BOTH], [FEES], [ServiceBusyError("busy")])
    answer = ask(graph)["answer"]
    assert "rendered fees" in answer
    assert "could not look this up right now" in answer


def test_an_academic_only_question_still_reports_busy() -> None:
    decision = IntentDecision(intent=Intent.ACADEMIC, rationale="x")
    graph, _, _ = build([decision], [], [ServiceBusyError("busy")])
    with pytest.raises(ServiceBusyError):
        ask(graph)

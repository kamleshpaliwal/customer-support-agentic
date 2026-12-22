"""LangGraph workflow construction.

Provider-specific model and MCP implementations are injected as dependencies so the
workflow remains testable and does not silently assume a vendor or database.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Protocol, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from support_agents.limits import ServiceBusyError
from support_agents.schemas import (
    ALL_BOARDS,
    FeeListingRequest,
    FeeLookupRequest,
    Intent,
    IntentDecision,
    SpecialistResult,
    with_class,
)


class IntentDetector(Protocol):
    async def detect(self, query: str) -> IntentDecision: ...


class Specialist(Protocol):
    async def respond(
        self,
        query: str,
        *,
        user_id: str,
        fee_lookup: FeeLookupRequest | None = None,
        request_id: str | None = None,
        fee_listing: FeeListingRequest | None = None,
    ) -> SpecialistResult: ...


class FinalResponder(Protocol):
    async def render(self, query: str, result: SpecialistResult) -> str: ...


@dataclass(frozen=True)
class GraphDependencies:
    intent_detector: IntentDetector
    finance_specialist: Specialist
    academic_specialist: Specialist
    final_responder: FinalResponder


class SupportState(TypedDict, total=False):
    request_id: str
    allow_mcp_elicitation: bool
    user_id: str
    query: str
    intent: Intent
    clarification_question: str | None
    clarification_mode: str | None
    clarification_options: list[str]
    fee_lookup: FeeLookupRequest | None
    fee_listing: FeeListingRequest | None
    academic_query: str | None  # academic part of a question that also asks about fees
    finance_result: SpecialistResult  # fee part of the answer when the intent is BOTH
    specialist_result: SpecialistResult
    answer: str
    limitations: list[str]
    tool_failed: bool
    node_timings_ms: dict[str, float]


def _academic_part(state: SupportState) -> str:
    if state["intent"] == Intent.BOTH:
        return state.get("academic_query") or state["query"]
    return state["query"]


def _fee_result_key(state: SupportState) -> str:
    return "finance_result" if state["intent"] == Intent.BOTH else "specialist_result"


def _after_fees(state: SupportState) -> str:
    return "academic" if state["intent"] == Intent.BOTH else "final_response"


def build_support_graph(dependencies: GraphDependencies, checkpointer=None):
    """Build and compile the support request graph with injected runtime adapters.

    ``checkpointer`` stores paused (clarification) runs. It defaults to in-process memory,
    which is only suitable for tests and single-process development.
    """

    async def detect_intent(state: SupportState) -> dict[str, object]:
        started = perf_counter()
        decision = await dependencies.intent_detector.detect(state["query"])
        timings = dict(state.get("node_timings_ms", {}))
        timings["detect_intent"] = round((perf_counter() - started) * 1000, 1)
        intent = decision.intent
        academic_query = decision.academic_query
        earlier_part = state.get("academic_query")
        if earlier_part and academic_query is None:
            # This pass follows a clarification. The reply was about the fee details, so do not
            # lose the academic part found before the pause.
            if intent == Intent.FINANCE:
                request = decision.fee_lookup or decision.fee_listing
                intent = Intent.BOTH
                academic_query = with_class(earlier_part, request.standard if request else None)
            elif intent == Intent.CLARIFICATION:
                academic_query = earlier_part
        return {
            "intent": intent,
            "academic_query": academic_query,
            "clarification_question": decision.clarification_question,
            "fee_lookup": decision.fee_lookup,
            "fee_listing": decision.fee_listing,
            "node_timings_ms": timings,
        }

    async def finance(state: SupportState) -> dict[str, object]:
        started = perf_counter()
        result = await dependencies.finance_specialist.respond(
            state["query"],
            user_id=state["user_id"],
            fee_lookup=state.get("fee_lookup"),
            request_id=state.get("request_id"),
            fee_listing=state.get("fee_listing"),
        )
        timings = dict(state.get("node_timings_ms", {}))
        timings["finance"] = round((perf_counter() - started) * 1000, 1)
        update: dict[str, object] = {
            _fee_result_key(state): result,
            "node_timings_ms": timings,
            "clarification_question": None,
            "clarification_mode": None,
            "clarification_options": [],
        }
        if result.needs_follow_up and result.follow_up_options:
            update.update(
                {
                    "clarification_question": result.answer,
                    "clarification_mode": (
                        "fee_listing_board_selection"
                        if state.get("fee_listing") is not None
                        else "fee_board_selection"
                    ),
                    "clarification_options": result.follow_up_options,
                }
            )
        return update

    async def academic(state: SupportState) -> dict[str, object]:
        started = perf_counter()
        try:
            result = await dependencies.academic_specialist.respond(
                _academic_part(state),
                user_id=state["user_id"],
                fee_lookup=None,
                request_id=(
                    state.get("request_id")
                    if state.get("allow_mcp_elicitation", False)
                    else None
                ),
            )
        except ServiceBusyError:
            if state["intent"] != Intent.BOTH:
                raise
            # The fee part is already answered; do not throw it away.
            result = SpecialistResult(
                specialist="academic",
                answer="I could not look this up right now. Please ask it again in a moment.",
                limitations=["The academic part of the question was not answered."],
            )
        timings = dict(state.get("node_timings_ms", {}))
        timings["academic"] = round((perf_counter() - started) * 1000, 1)
        return {"specialist_result": result, "node_timings_ms": timings}

    async def clarification(state: SupportState) -> Command:
        question = state.get("clarification_question")
        options = state.get("clarification_options", [])
        mode = state.get("clarification_mode")
        answer = interrupt(
            {
                "kind": mode or "clarification",
                "question": question
                or "Could you clarify whether your question is about finance or academics?",
                "intent": Intent(state.get("intent", Intent.CLARIFICATION)).value,
                "options": options,
            }
        )
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("A non-empty clarification answer is required to resume the graph.")

        if mode == "fee_listing_board_selection":
            listing = state.get("fee_listing")
            selected = next(
                (option for option in options if option.casefold() == answer.strip().casefold()),
                None,
            )
            if selected is not None and listing is not None:
                choice = {"all_boards": True} if selected == ALL_BOARDS else {"board": selected}
                return Command(
                    goto="finance",
                    update={
                        "fee_listing": listing.model_copy(update=choice),
                        "clarification_question": None,
                        "clarification_mode": None,
                        "clarification_options": [],
                    },
                )
            return Command(
                goto=_after_fees(state),
                update={
                    _fee_result_key(state): SpecialistResult(
                        specialist="finance",
                        answer=(
                            "Understood. I cancelled the fee list. "
                            "Ask again and choose a board when you are ready."
                        ),
                        limitations=["No fee list was produced because no board was chosen."],
                    ),
                    "clarification_question": None,
                    "clarification_mode": None,
                    "clarification_options": [],
                },
            )

        if mode == "fee_board_selection":
            selected_board = next(
                (option for option in options if option.casefold() == answer.strip().casefold()),
                None,
            )
            if selected_board is None and len(options) == 1 and answer.strip().casefold() in {
                "yes",
                "y",
                "correct",
                "use it",
                "use that",
            }:
                selected_board = options[0]

            if selected_board is not None and state.get("fee_lookup") is not None:
                updated_lookup = state["fee_lookup"].model_copy(
                    update={"board": selected_board}
                )
                return Command(
                    goto="finance",
                    update={
                        "fee_lookup": updated_lookup,
                        "clarification_question": None,
                        "clarification_mode": None,
                        "clarification_options": [],
                    },
                )

            result = SpecialistResult(
                specialist="finance",
                answer=(
                    "Understood. I cancelled the lookup because no exact board was confirmed. "
                    "Please submit a new question with the board name you want checked."
                ),
                limitations=["No fee record was queried for a similar board without confirmation."],
            )
            return Command(
                goto=_after_fees(state),
                update={
                    _fee_result_key(state): result,
                    "clarification_question": None,
                    "clarification_mode": None,
                    "clarification_options": [],
                },
            )

        # Re-run routing against the original question plus the user's clarification.
        # The specialist will only be called after the required fields validate.
        combined_query = (
            f"Original request: {state['query']}\n"
            f"User clarification: {answer.strip()}"
        )
        return Command(
            goto="detect_intent",
            update={"query": combined_query, "clarification_question": None},
        )

    async def unsupported(_: SupportState) -> dict[str, object]:
        result = SpecialistResult(
            specialist="supervisor",
            answer="I can help with finance or academic questions. Please rephrase your request in one of those areas.",
            limitations=["The request did not match a supported area."],
        )
        return {"specialist_result": result}

    async def render_part(query: str, result: SpecialistResult) -> str:
        # Without evidence there is nothing to word, and a model could confuse the two parts.
        if not result.evidence:
            return result.answer
        return await dependencies.final_responder.render(query, result)

    async def final_response(state: SupportState) -> dict[str, object]:
        started = perf_counter()
        result = state["specialist_result"]
        limitations = result.limitations
        tool_failed = result.tool_failed
        if state["intent"] == Intent.BOTH:
            fees = state["finance_result"]
            fee_answer = await render_part(state["query"], fees)
            academic_answer = await render_part(_academic_part(state), result)
            answer = f"Fees\n{fee_answer}\n\nAcademics\n{academic_answer}"
            limitations = [*fees.limitations, *result.limitations]
            tool_failed = fees.tool_failed or result.tool_failed
        else:
            answer = await dependencies.final_responder.render(state["query"], result)
        timings = dict(state.get("node_timings_ms", {}))
        timings["final_response"] = round((perf_counter() - started) * 1000, 1)
        return {
            "answer": answer,
            "limitations": limitations,
            "tool_failed": tool_failed,
            "node_timings_ms": timings,
        }

    def route(state: SupportState) -> str:
        return {
            Intent.FINANCE: "finance",
            Intent.BOTH: "finance",  # then academic, see route_after_finance
            Intent.ACADEMIC: "academic",
            Intent.CLARIFICATION: "clarification",
            Intent.UNSUPPORTED: "unsupported",
        }[Intent(state["intent"])]

    def route_after_finance(state: SupportState) -> str:
        return "clarification" if state.get("clarification_question") else _after_fees(state)

    builder = StateGraph(SupportState)
    builder.add_node("detect_intent", detect_intent)
    builder.add_node("finance", finance)
    builder.add_node("academic", academic)
    builder.add_node("clarification", clarification)
    builder.add_node("unsupported", unsupported)
    builder.add_node("final_response", final_response)
    builder.add_edge(START, "detect_intent")
    builder.add_conditional_edges(
        "detect_intent",
        route,
        {
            "finance": "finance",
            "academic": "academic",
            "clarification": "clarification",
            "unsupported": "unsupported",
        },
    )
    builder.add_conditional_edges(
        "finance",
        route_after_finance,
        {
            "clarification": "clarification",
            "academic": "academic",
            "final_response": "final_response",
        },
    )
    for node in ("academic", "unsupported"):
        builder.add_edge(node, "final_response")
    builder.add_edge("final_response", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())

"""A failed tool call is visible in the API response, whichever specialist it hit."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from support_agents.agents.academic_specialist import AcademicSpecialist
from support_agents.agents.finance_specialist import FinanceSpecialist
from support_agents.api import create_app
from support_agents.graph import GraphDependencies, build_support_graph
from support_agents.mcp.client import AcademicMCPClientError, FeeMCPClientError
from support_agents.schemas import (
    FeeListingRequest,
    FeeLookupRequest,
    Intent,
    IntentDecision,
    SpecialistResult,
)


class Detector:
    def __init__(self, intent: Intent) -> None:
        self.intent = intent

    async def detect(self, query: str) -> IntentDecision:
        lookup = FeeLookupRequest(board="DEMO-CBSE", standard="Class 8", academic_year="2026-2027")
        return IntentDecision(
            intent=self.intent,
            rationale="test",
            fee_lookup=None if self.intent is Intent.ACADEMIC else lookup,
            academic_query="Class 8 science?" if self.intent is Intent.BOTH else None,
        )


class Specialist:
    def __init__(self, name: str, failed: bool) -> None:
        self.result = SpecialistResult(specialist=name, answer=name, tool_failed=failed)

    async def respond(self, query: str, **kwargs) -> SpecialistResult:
        return self.result


class Responder:
    async def render(self, query: str, result: SpecialistResult) -> str:
        return result.answer


@pytest.mark.parametrize(
    ("intent", "fees_failed", "academic_failed", "expected"),
    [
        (Intent.FINANCE, True, False, True),
        (Intent.ACADEMIC, False, True, True),
        (Intent.BOTH, True, False, True),
        (Intent.BOTH, False, True, True),
        (Intent.BOTH, False, False, False),
    ],
)
def test_response_reports_tool_failure(intent, fees_failed, academic_failed, expected) -> None:
    graph = build_support_graph(
        GraphDependencies(
            Detector(intent),
            Specialist("finance", fees_failed),
            Specialist("academic", academic_failed),
            Responder(),
        )
    )
    with TestClient(create_app(graph=graph)) as client:
        response = client.post("/api/v1/query", json={"query": "question"})
    assert response.status_code == 200
    assert response.json()["tool_failed"] is expected


def test_failed_fee_listing_is_flagged_and_logged(caplog) -> None:
    class Client:
        async def list_fees(self, request):
            raise FeeMCPClientError("boom")

    result = asyncio.run(
        FinanceSpecialist(Client()).respond(
            "annual fees?",
            user_id="u",
            fee_listing=FeeListingRequest(billing_frequency="annual", board="DEMO-CBSE"),
        )
    )
    assert result.tool_failed is True
    assert "Fee listing over MCP failed" in caplog.text


def test_failed_academic_search_is_flagged() -> None:
    class Agent:
        async def ainvoke(self, *args, **kwargs):
            raise AcademicMCPClientError("boom")

    specialist = AcademicSpecialist.__new__(AcademicSpecialist)
    specialist.agent = Agent()
    result = asyncio.run(specialist.respond("science?", user_id="u"))
    assert result.tool_failed is True

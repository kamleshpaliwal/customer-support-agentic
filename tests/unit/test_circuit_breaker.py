"""The model circuit opens on repeated outages, fails fast, and recovers with one test call."""

from __future__ import annotations

import asyncio
from email.message import Message
from urllib.error import HTTPError, URLError
from uuid import uuid4

import httpx
import ollama
import pytest
from botocore.exceptions import ClientError, ReadTimeoutError
from fastapi.testclient import TestClient
from langchain_ollama import ChatOllama

from support_agents.agents import academic_specialist as academic_module
from support_agents.agents.final_responder import OllamaFinalResponder
from support_agents.agents.supervisor import IntentDetectionError, OllamaIntentDetector
from support_agents.api import create_app
from support_agents.circuit_breaker import (
    CircuitBreaker,
    CircuitState,
    ModelUnavailableError,
    get_circuit_breaker,
    is_outage,
)
from support_agents.limits import ConcurrencyLimiter, ServiceBusyError
from support_agents.schemas import SpecialistResult


class Clock:
    now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def breaker(clock: Clock) -> CircuitBreaker:
    return CircuitBreaker("test:model", failure_threshold=2, recovery_seconds=30, clock=clock)


LIMITER = ConcurrencyLimiter(0, 1)


async def _call(breaker: CircuitBreaker, error: BaseException | None = None) -> None:
    async with breaker.call(LIMITER):
        if error is not None:
            raise error


async def _fail(breaker: CircuitBreaker, times: int = 1) -> None:
    for _ in range(times):
        with pytest.raises(URLError):
            await _call(breaker, URLError("down"))


def _http_error(status: int) -> HTTPError:
    return HTTPError("http://ollama", status, "error", Message(), None)


def _aws_error(code: str, status: int) -> ClientError:
    return ClientError(
        {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, "Converse"
    )


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (URLError("refused"), True),
        (TimeoutError(), True),
        (ConnectionError(), True),
        (httpx.ReadTimeout("slow"), True),
        (ReadTimeoutError(endpoint_url="https://aws"), True),
        (_http_error(500), True),
        (_http_error(404), False),
        (ollama.ResponseError("overloaded", 503), True),
        (ollama.ResponseError("model not found", 404), False),
        (_aws_error("ThrottlingException", 400), True),
        (_aws_error("SomethingNew", 503), True),
        (_aws_error("AccessDeniedException", 403), False),
        (ValueError("bad output"), False),
    ],
)
def test_only_outages_count(error: Exception, expected: bool) -> None:
    assert is_outage(error) is expected


def test_wrapped_outage_is_recognised() -> None:
    wrapper = RuntimeError("wrapped")
    wrapper.__cause__ = httpx.ConnectError("refused")
    assert is_outage(wrapper)


def test_opens_after_consecutive_outages_and_reports_the_wait(breaker, clock) -> None:
    async def scenario() -> None:
        await _fail(breaker)
        await _call(breaker)  # a success resets the count
        await _fail(breaker)
        assert breaker.state is CircuitState.CLOSED
        await _fail(breaker)
        assert breaker.state is CircuitState.OPEN
        clock.now += 10
        with pytest.raises(ModelUnavailableError) as raised:
            await _call(breaker)
        assert raised.value.retry_after_seconds == 20

    asyncio.run(scenario())


def test_half_open_allows_one_test_call_and_success_closes(breaker, clock) -> None:
    async def scenario() -> None:
        await _fail(breaker, 2)
        clock.now += 30
        async with breaker.call(LIMITER):
            assert breaker.state is CircuitState.HALF_OPEN
            with pytest.raises(ModelUnavailableError):
                await _call(breaker)
        assert breaker.state is CircuitState.CLOSED
        await _fail(breaker)  # the old failures no longer count
        assert breaker.state is CircuitState.CLOSED

    asyncio.run(scenario())


def test_failed_test_call_reopens_for_a_full_wait(breaker, clock) -> None:
    async def scenario() -> None:
        await _fail(breaker, 2)
        clock.now += 30
        await _fail(breaker)
        with pytest.raises(ModelUnavailableError) as raised:
            await _call(breaker)
        assert raised.value.retry_after_seconds == 30

    asyncio.run(scenario())


def test_cancelled_test_call_does_not_block_recovery(breaker, clock) -> None:
    async def scenario() -> None:
        await _fail(breaker, 2)
        clock.now += 30
        with pytest.raises(asyncio.CancelledError):
            await _call(breaker, asyncio.CancelledError())
        await _call(breaker)
        assert breaker.state is CircuitState.CLOSED

    asyncio.run(scenario())


def test_late_success_does_not_close_an_open_circuit(breaker) -> None:
    async def scenario() -> None:
        async with breaker.call(LIMITER):
            await _fail(breaker, 2)
        assert breaker.state is CircuitState.OPEN

    asyncio.run(scenario())


def test_queued_call_is_rejected_when_the_circuit_opens_while_it_waits(breaker) -> None:
    limiter = ConcurrencyLimiter(1, 5)

    async def scenario() -> None:
        async with limiter.slot():
            queued = asyncio.create_task(breaker.call(limiter).__aenter__())
            await asyncio.sleep(0)
            await _fail(breaker, 2)
        with pytest.raises(ModelUnavailableError):
            await queued

    asyncio.run(scenario())


def test_waiting_for_a_slot_is_not_an_outage(breaker) -> None:
    limiter = ConcurrencyLimiter(1, 0.01)

    async def scenario() -> None:
        async with limiter.slot():
            for _ in range(3):
                with pytest.raises(ServiceBusyError):
                    async with breaker.call(limiter):
                        pass
        assert breaker.state is CircuitState.CLOSED

    asyncio.run(scenario())


def test_zero_threshold_disables_the_breaker() -> None:
    breaker = CircuitBreaker("test:model", failure_threshold=0, recovery_seconds=30)
    asyncio.run(_fail(breaker, 10))
    assert breaker.state is CircuitState.CLOSED


def test_roles_share_a_circuit_and_stop_calling_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def down(self, query):
        calls.append("supervisor")
        raise URLError("refused")

    async def unexpected(self, *args, **kwargs):
        calls.append("academic")

    monkeypatch.setattr(OllamaIntentDetector, "_classify", down)
    monkeypatch.setattr(ChatOllama, "_agenerate", unexpected)
    monkeypatch.setattr(OllamaFinalResponder, "_render", lambda *_: calls.append("final"))
    detector = OllamaIntentDetector(model="shared")
    threshold = get_circuit_breaker("ollama", "shared")._threshold
    report = SpecialistResult(specialist="supervisor", answer="Specialist text.")

    async def scenario() -> None:
        for _ in range(threshold):
            with pytest.raises(IntentDetectionError):
                await detector.detect("fees?")
        with pytest.raises(ModelUnavailableError):
            await detector.detect("fees?")
        with pytest.raises(ModelUnavailableError):
            await academic_module._LimitedChatOllama(model="shared")._agenerate([])
        # The final responder still answers, from the specialist's own text.
        answer = await OllamaFinalResponder(model="shared").render("hi", report)
        assert answer == "Specialist text."

    asyncio.run(scenario())
    assert calls == ["supervisor"] * threshold
    assert get_circuit_breaker("ollama", "other").state is CircuitState.CLOSED


def test_api_returns_503_with_the_remaining_wait() -> None:
    class DownGraph:
        async def ainvoke(self, *args, **kwargs):
            raise ModelUnavailableError("ollama:secret-model", 17)

    request_id = str(uuid4())
    with TestClient(create_app(graph=DownGraph())) as client:
        first = client.post("/api/v1/query", json={"query": "fees?", "request_id": request_id})
        resumed = client.post(f"/api/v1/query/{request_id}/resume", json={"answer": "CBSE"})
    for reply in (first, resumed):
        assert reply.status_code == 503
        assert reply.headers["retry-after"] == "17"
        assert "17 seconds" in reply.json()["error"]
        assert "secret-model" not in reply.text

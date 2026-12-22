"""Circuit breaker for model calls: stop calling a model that is clearly down.

After a number of outage failures in a row the circuit opens, and calls fail immediately with
``ModelUnavailableError`` instead of each waiting for its own timeout. When the recovery time has
passed, one test call goes through: success closes the circuit, another outage opens it again.

There is one breaker per provider and model in each API process, shared by every agent role
that uses the model. All state changes happen on the event loop, so no lock is needed.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from enum import StrEnum
from functools import cache
from http.client import HTTPException
from urllib.error import HTTPError, URLError

import httpx
from botocore.exceptions import ClientError, HTTPClientError
from botocore.exceptions import ConnectionError as BotoConnectionError

from support_agents.limits import ConcurrencyLimiter, ServiceBusyError
from support_agents.settings import get_settings

logger = logging.getLogger(__name__)

_CONNECTION_ERRORS = (
    ConnectionError,
    TimeoutError,
    URLError,
    HTTPException,
    httpx.TransportError,
    BotoConnectionError,
    HTTPClientError,
)
_AWS_OUTAGE_CODES = {
    "InternalServerException",
    "ModelNotReadyException",
    "ModelTimeoutException",
    "ServiceUnavailableException",
    "ThrottlingException",
}


class ModelUnavailableError(ServiceBusyError):
    """The circuit is open, so the model was not called."""

    def __init__(self, name: str, retry_after_seconds: int) -> None:
        super().__init__(f"Circuit for {name} is open.")
        self.retry_after_seconds = retry_after_seconds


def is_outage(error: BaseException) -> bool:
    """Whether the error means the model service is down or overloaded.

    A rejected request (other 4xx) or unusable model output does not count: the service answered.
    """
    current: BaseException | None = error
    while current is not None:
        if isinstance(current, ClientError):
            code = current.response.get("Error", {}).get("Code")
            status = current.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
            return code in _AWS_OUTAGE_CODES or status == 429 or status >= 500
        # HTTPError is a URLError, so check its status before the connection errors.
        status = (
            current.code
            if isinstance(current, HTTPError)
            else getattr(current, "status_code", None)
        )
        if isinstance(status, int) and status > 0:
            return status == 429 or status >= 500
        if isinstance(current, _CONNECTION_ERRORS):
            return True
        current = current.__cause__
    return False


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        failure_threshold: int,
        recovery_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.state = CircuitState.CLOSED
        self._threshold = failure_threshold  # 0 disables the breaker
        self._recovery_seconds = recovery_seconds
        self._clock = clock
        self._failures = 0
        self._opened_at = 0.0
        self._generation = 0  # changes with the state, so late results are ignored

    @asynccontextmanager
    async def call(self, limiter: ConcurrencyLimiter) -> AsyncIterator[None]:
        """Wrap one model call: check the circuit, take a model slot, record the outcome."""
        self._check()  # fail before queueing for a slot
        async with limiter.slot():
            async with self._guard():  # checks again: it may have opened while queueing
                yield

    def _check(self) -> None:
        if self.state is CircuitState.CLOSED:
            return
        remaining = self._opened_at + self._recovery_seconds - self._clock()
        if self.state is CircuitState.OPEN and remaining <= 0:
            return
        raise ModelUnavailableError(self.name, max(1, math.ceil(remaining)))

    @asynccontextmanager
    async def _guard(self) -> AsyncIterator[None]:
        if self._threshold <= 0:
            yield
            return
        self._check()
        if self.state is CircuitState.OPEN:
            self._set_state(CircuitState.HALF_OPEN)  # this call is the test call
        generation = self._generation
        try:
            yield
        except Exception as error:
            if generation == self._generation:
                if is_outage(error):
                    self._record_outage(error)
                else:
                    self._record_response()
            raise
        except BaseException:
            # Cancelled: nothing was learned. Reopen without a new wait so another call can test.
            if generation == self._generation and self.state is CircuitState.HALF_OPEN:
                self._set_state(CircuitState.OPEN)
            raise
        else:
            if generation == self._generation:
                self._record_response()

    def _record_response(self) -> None:
        self._failures = 0
        if self.state is not CircuitState.CLOSED:
            self._set_state(CircuitState.CLOSED)

    def _record_outage(self, error: Exception) -> None:
        self._failures += 1
        if self.state is CircuitState.HALF_OPEN or self._failures >= self._threshold:
            self._opened_at = self._clock()
            self._set_state(CircuitState.OPEN, reason=type(error).__name__)

    def _set_state(self, state: CircuitState, reason: str = "") -> None:
        self.state = state
        self._generation += 1
        level = logging.WARNING if state is CircuitState.OPEN else logging.INFO
        logger.log(level, "Model circuit %s is now %s %s", self.name, state.value, reason)


@cache
def get_circuit_breaker(provider: str, model: str) -> CircuitBreaker:
    """Return this process's shared breaker for one provider and model."""
    settings = get_settings()
    return CircuitBreaker(
        f"{provider}:{model}",
        settings.model_circuit_failure_threshold,
        settings.model_circuit_recovery_seconds,
    )

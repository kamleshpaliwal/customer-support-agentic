"""Which database failures are retried, and how often (no PostgreSQL needed)."""

import asyncio

import asyncpg
import pytest

from support_agents.db import reads

ROWS = [{"board": "DEMO-CBSE"}]


class FakePool:
    """Raises the given errors in order, then returns rows."""

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0

    async def fetch(self, query, *args, timeout):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return ROWS


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    """Record the retry delays instead of sleeping."""
    recorded = []

    async def no_sleep(seconds):
        recorded.append(seconds)

    monkeypatch.setattr("support_agents.retry.asyncio.sleep", no_sleep)
    return recorded


def _fetch(pool):
    return asyncio.run(reads.fetch_with_retry(pool, "SELECT 1"))


@pytest.mark.parametrize(
    "error",
    [
        ConnectionRefusedError("refused"),
        OSError("Multiple exceptions: connect call failed"),
        asyncpg.ConnectionDoesNotExistError("closed in the middle of operation"),
        asyncpg.CannotConnectNowError("the database system is starting up"),
        asyncpg.AdminShutdownError("terminating connection"),
        asyncpg.InterfaceError("connection is closed"),
    ],
)
def test_recovers_on_the_second_attempt(error, waits):
    pool = FakePool(error)
    assert _fetch(pool) == ROWS
    assert pool.calls == 2
    assert waits == [0.5]


def test_gives_up_after_three_attempts(waits):
    pool = FakePool(*[ConnectionRefusedError("refused")] * 5)
    with pytest.raises(reads.DatabaseUnavailableError) as raised:
        _fetch(pool)
    assert isinstance(raised.value.__cause__, ConnectionRefusedError)
    assert pool.calls == 3
    assert waits == [0.5, 1.0]


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError(),
        asyncpg.QueryCanceledError("statement timeout"),
        asyncpg.UndefinedTableError("relation does not exist"),
        asyncpg.InterfaceError("pool is closing"),
    ],
)
def test_other_errors_are_not_retried(error, waits):
    pool = FakePool(error)
    with pytest.raises(type(error)):
        _fetch(pool)
    assert pool.calls == 1
    assert waits == []

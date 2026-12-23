"""Read queries that survive a brief PostgreSQL outage, such as a restart."""

from __future__ import annotations

from typing import Any

import asyncpg

from support_agents.retry import retry


class DatabaseUnavailableError(RuntimeError):
    """PostgreSQL could not be reached, or closed the connection during the query."""


def is_database_unavailable(error: BaseException) -> bool:
    """True for a lost or refused connection; False for timeouts and errors in the query itself."""
    if isinstance(error, TimeoutError):
        return False  # a subclass of OSError; retrying could overload a slow database
    if isinstance(error, asyncpg.InterfaceError):
        return "connection is closed" in str(error)  # other interface errors are misuse
    return isinstance(
        error,
        OSError  # asyncio raises a plain OSError when every address of a host refuses
        | asyncpg.PostgresConnectionError
        | asyncpg.CannotConnectNowError  # starting up or shutting down
        | asyncpg.AdminShutdownError
        | asyncpg.CrashShutdownError,
    )


@retry(max_attempts=3, delay_seconds=0.5, exceptions=(DatabaseUnavailableError,))
async def fetch_with_retry(
    pool: asyncpg.Pool, query: str, *args: object, timeout: float = 10
) -> list[Any]:
    """Run a read-only query, retrying after 0.5 s and 1 s if the database is unavailable.

    Use it for reads only: a write may have been committed before the connection was lost.
    """
    try:
        return await pool.fetch(query, *args, timeout=timeout)
    except Exception as error:
        if is_database_unavailable(error):
            raise DatabaseUnavailableError("PostgreSQL is unavailable.") from error
        raise

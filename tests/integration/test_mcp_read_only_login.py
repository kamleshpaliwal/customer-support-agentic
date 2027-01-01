"""The MCP server's database login can read its two tables and nothing else."""

from __future__ import annotations

import asyncio
import socket
from urllib.parse import urlparse
from uuid import uuid4

import asyncpg
import pytest
from pydantic import SecretStr

from support_agents.db import connection as db
from support_agents.settings import get_settings


def _database_reachable() -> bool:
    try:
        url = urlparse(get_settings().database_url)
        with socket.create_connection((url.hostname, url.port or 5432), timeout=1):
            return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _database_reachable(), reason="PostgreSQL is not reachable")

# WHERE false / no rows: even if a protection were missing, these would change no data.
WRITES = (
    "DELETE FROM fees WHERE false",
    "UPDATE fees SET amount = 0 WHERE false",
    "INSERT INTO fees SELECT * FROM fees WHERE false",
    "DELETE FROM academic_documents WHERE false",
    "CREATE TABLE mcp_should_not_exist (id int)",
)


def test_mcp_login_can_read_but_never_write(monkeypatch: pytest.MonkeyPatch) -> None:
    role = f"mcp_test_{uuid4().hex[:12]}"
    settings = get_settings().model_copy(
        update={"mcp_database_user": role, "mcp_database_password": SecretStr("it's @ test/1")}
    )
    monkeypatch.setattr(db, "get_settings", lambda: settings)

    async def scenario() -> None:
        admin = await asyncpg.connect(settings.database_url)
        try:
            async with admin.transaction():
                assert await db.grant_mcp_login(admin)
            assert await db.grant_mcp_login(admin)  # safe to repeat
            pool = await db.create_pool(for_mcp=True)
            try:
                async with pool.acquire() as reader:
                    assert await reader.fetchval("SELECT current_user") == role
                    await reader.fetchval("SELECT count(*) FROM fees")
                    await reader.fetchval("SELECT count(*) FROM academic_documents")
                    with pytest.raises(asyncpg.ReadOnlySQLTransactionError):
                        await reader.execute("CREATE TABLE mcp_should_not_exist (id int)")
                    # An attacker who can run SQL can switch read-only mode off.
                    # The login's permissions must still refuse every write.
                    await reader.execute("SET default_transaction_read_only = off")
                    for statement in WRITES:
                        with pytest.raises(asyncpg.InsufficientPrivilegeError):
                            await reader.execute(statement)
                    for table in ("request_owners", "pending_elicitations"):
                        with pytest.raises(asyncpg.InsufficientPrivilegeError):
                            await reader.fetchval(f"SELECT count(*) FROM {table}")
            finally:
                await pool.close()
        finally:
            if await admin.fetchval("SELECT 1 FROM pg_roles WHERE rolname = $1", role):
                await admin.execute(f"DROP OWNED BY {role}")
                await admin.execute(f"DROP ROLE {role}")
            await admin.close()

    asyncio.run(scenario())


def test_a_login_that_can_write_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    owner = urlparse(get_settings().database_url).username
    settings = get_settings().model_copy(
        update={"mcp_database_user": owner, "mcp_database_password": SecretStr("x")}
    )
    monkeypatch.setattr(db, "get_settings", lambda: settings)

    async def scenario() -> None:
        admin = await asyncpg.connect(settings.database_url)
        try:
            with pytest.raises(ValueError, match="can write"):
                await db.grant_mcp_login(admin)
        finally:
            await admin.close()

    asyncio.run(scenario())

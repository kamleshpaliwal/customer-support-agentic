"""PostgreSQL connection setup and schema initialization."""

from pathlib import Path

import asyncpg

from support_agents.settings import get_settings


MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


async def create_pool(*, for_mcp: bool = False) -> asyncpg.Pool:
    """Open a pool. ``for_mcp`` uses the MCP server's login and read-only transactions."""
    settings = get_settings()
    return await asyncpg.create_pool(
        dsn=settings.mcp_database_url if for_mcp else settings.database_url,
        min_size=1,
        max_size=10,
        command_timeout=10,
        max_inactive_connection_lifetime=300,
        server_settings={"default_transaction_read_only": "on"} if for_mcp else None,
    )


async def grant_mcp_login(connection: asyncpg.Connection) -> bool:
    """Create the MCP server's login if configured, allowed only to read the tables it needs."""
    settings = get_settings()
    user, password = settings.mcp_database_user, settings.mcp_database_password
    if not user or not password:
        return False

    async def run(template: str, *args: str) -> None:
        # Role statements take no parameters; format() quotes the names and the password.
        placeholders = "".join(f", ${n}::text" for n in range(2, len(args) + 2))
        await connection.execute(
            await connection.fetchval(f"SELECT format($1::text{placeholders})", template, *args)
        )

    role = await connection.fetchrow(
        """
        SELECT rolsuper OR rolcreaterole OR rolcreatedb OR rolbypassrls
               OR has_table_privilege(oid, 'fees', 'INSERT, UPDATE, DELETE, TRUNCATE')
               OR has_table_privilege(
                   oid, 'academic_documents', 'INSERT, UPDATE, DELETE, TRUNCATE')
               AS can_write
        FROM pg_roles WHERE rolname = $1
        """,
        user,
    )
    if role is not None and role["can_write"]:
        raise ValueError(f"Database user {user!r} can write; use a separate MCP_DATABASE_USER.")
    verb = "CREATE" if role is None else "ALTER"
    await run(f"{verb} ROLE %I LOGIN PASSWORD %L", user, password.get_secret_value())
    database = await connection.fetchval("SELECT current_database()")
    await run("GRANT CONNECT ON DATABASE %I TO %I", database, user)
    await run("GRANT USAGE ON SCHEMA public TO %I", user)
    await run("GRANT SELECT ON fees, academic_documents TO %I", user)
    return True


async def initialize_schema() -> None:
    """Apply the initial schema migration for local setup and first deployment."""

    migrations = sorted(MIGRATIONS_DIR.glob("*.sql"))
    pool = await create_pool()
    try:
        async with pool.acquire() as connection:
            async with connection.transaction():
                for migration in migrations:
                    await connection.execute(migration.read_text(encoding="utf-8"))
                await grant_mcp_login(connection)
    finally:
        await pool.close()

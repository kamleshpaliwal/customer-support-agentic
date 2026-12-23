"""A real dropped connection: reads go through a local TCP proxy that is stopped and restarted."""

from __future__ import annotations

import asyncio
from urllib.parse import urlsplit

import asyncpg
import pytest

from support_agents.db.reads import DatabaseUnavailableError, fetch_with_retry
from support_agents.settings import get_settings
from tests.integration.test_incremental_ingest import pytestmark  # noqa: F401


class Proxy:
    """Forwards to PostgreSQL. Stopping it looks like an outage without touching the database."""

    def __init__(self, host: str, port: int) -> None:
        self.target = (host, port)
        self.port = 0
        self.server: asyncio.Server | None = None
        self.writers: set[asyncio.StreamWriter] = set()

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", self.port)
        self.port = self.server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        assert self.server is not None
        self.server.close()
        for writer in self.writers:
            writer.transport.abort()
        self.writers.clear()
        await asyncio.sleep(0.05)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        upstream_reader, upstream_writer = await asyncio.open_connection(*self.target)
        self.writers |= {writer, upstream_writer}
        await asyncio.gather(
            self._copy(reader, upstream_writer), self._copy(upstream_reader, writer)
        )

    @staticmethod
    async def _copy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while data := await reader.read(65536):
                writer.write(data)
                await writer.drain()
        except OSError:
            pass
        finally:
            writer.close()


def test_read_recovers_from_a_short_outage_and_reports_a_long_one():
    async def scenario() -> None:
        url = urlsplit(get_settings().database_url)
        proxy = Proxy(url.hostname or "localhost", url.port or 5432)
        await proxy.start()
        pool = await asyncpg.create_pool(
            user=url.username,
            password=url.password,
            database=url.path.lstrip("/"),
            host="127.0.0.1",
            port=proxy.port,
            ssl=False,
            min_size=1,
        )
        try:
            assert (await fetch_with_retry(pool, "SELECT 1 AS one"))[0]["one"] == 1

            await proxy.stop()
            read = asyncio.create_task(fetch_with_retry(pool, "SELECT 2 AS two"))
            await asyncio.sleep(0.2)  # the first attempt has failed by now
            assert not read.done()
            await proxy.start()
            assert (await read)[0]["two"] == 2

            await proxy.stop()
            with pytest.raises(DatabaseUnavailableError):
                await fetch_with_retry(pool, "SELECT 3")
        finally:
            pool.terminate()
            await proxy.stop()

    asyncio.run(scenario())

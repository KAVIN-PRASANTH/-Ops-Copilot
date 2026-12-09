"""Async PostgreSQL connection pool with pgvector type registration."""

import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool


def selector_loop_factory(use_subprocess: bool = False):
    """Uvicorn `--loop` factory guaranteeing SelectorEventLoop on Windows for psycopg3."""
    _ = use_subprocess
    return asyncio.SelectorEventLoop


async def _configure_connection(conn: AsyncConnection) -> None:
    """Register pgvector codecs on each newly opened async connection."""
    await register_vector_async(conn)


class DatabaseManager:
    """Thin lifecycle wrapper around psycopg3 AsyncConnectionPool."""

    def __init__(self, database_url: str, *, min_size: int = 1, max_size: int = 10) -> None:
        self.database_url = database_url
        self._pool = AsyncConnectionPool(
            conninfo=database_url,
            min_size=min_size,
            max_size=max_size,
            open=False,
            configure=_configure_connection,
            kwargs={"row_factory": dict_row},
        )
        self._opened = False

    async def open(self) -> None:
        if not self._opened:
            if sys.platform == "win32" and isinstance(
                asyncio.get_running_loop(), asyncio.ProactorEventLoop
            ):
                raise RuntimeError(
                    "psycopg3 async requires SelectorEventLoop on Windows. "
                    "Start the server with `python -m copilot` or "
                    "`uvicorn copilot.api.app:app --loop copilot.db.pool:selector_loop_factory`."
                )
            await self._pool.open(wait=True)
            self._opened = True

    async def close(self) -> None:
        if self._opened:
            await self._pool.close()
            self._opened = False

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[AsyncConnection]:
        if not self._opened:
            await self.open()
        async with self._pool.connection() as conn:
            yield conn

    async def ping(self) -> bool:
        try:
            async with self.connection() as conn, conn.cursor() as cur:
                await cur.execute("SELECT 1 AS ok")
                row = await cur.fetchone()
                return bool(row and row["ok"] == 1)
        except Exception:
            return False


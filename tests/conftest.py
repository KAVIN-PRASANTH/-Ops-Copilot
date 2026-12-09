"""Shared pytest fixtures: FakeRedis, seeded Test App, and async ASGI client."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio

from copilot.api.app import create_app
from copilot.config import Settings


class FakeRedis:
    """Minimal async Redis test double supporting exact keys, hashes, TTL, and ping."""

    def __init__(self, *, fail_all: bool = False) -> None:
        self.fail_all = fail_all
        self._kv: dict[str, str] = {}
        self._hashes: dict[str, dict[str, str]] = {}

    async def ping(self) -> bool:
        if self.fail_all:
            raise ConnectionError("Simulated Redis outage")
        return True

    async def get(self, key: str) -> str | None:
        if self.fail_all:
            raise ConnectionError("Simulated Redis outage")
        return self._kv.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        _ = ex
        if self.fail_all:
            raise ConnectionError("Simulated Redis outage")
        self._kv[key] = value
        return True

    async def hgetall(self, name: str) -> dict[str, str]:
        if self.fail_all:
            raise ConnectionError("Simulated Redis outage")
        return dict(self._hashes.get(name, {}))

    async def hset(self, name: str, key: str, value: str) -> int:
        if self.fail_all:
            raise ConnectionError("Simulated Redis outage")
        self._hashes.setdefault(name, {})[key] = value
        return 1

    async def expire(self, name: str, time: int) -> bool:
        _ = (name, time)
        return True

    async def keys(self, pattern: str) -> list[str]:
        _ = pattern
        return list(self._kv.keys())

    async def delete(self, *names: str) -> int:
        removed = 0
        for name in names:
            if name in self._kv:
                del self._kv[name]
                removed += 1
        return removed

    async def aclose(self) -> None:
        return None


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        _env_file=None,
        app_env="test",
        database_backend="memory",
        redis_enabled=True,
        llm_provider="mock",
        reranker_backend="heuristic",
        agent_max_steps=6,
        agent_max_retries=2,
    )


@pytest_asyncio.fixture
async def copilot_app(test_settings: Settings) -> AsyncIterator[Any]:
    fake_redis = FakeRedis()
    app = create_app(test_settings, redis_client=fake_redis, auto_seed_docs=False)  # type: ignore[arg-type]
    await app.state.container.startup(auto_seed_docs=False)
    fixtures_docs = Path(__file__).resolve().parent / "fixtures" / "docs"
    await app.state.container.ingestion.ingest_directory(fixtures_docs)
    try:
        yield app
    finally:
        await app.state.container.shutdown()


@pytest_asyncio.fixture
async def async_client(copilot_app: Any) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=copilot_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


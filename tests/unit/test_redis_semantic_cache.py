"""Unit tests for Redis exact + semantic caching, ops bypass, and graceful degradation."""

import pytest
from tests.conftest import FakeRedis

from copilot.cache.redis_cache import SemanticCache
from copilot.config import Settings
from copilot.providers.llm import DeterministicMockProvider
from copilot.schemas.chat import ChatResponse, Citation, TelemetryMetrics


def _sample_response(query_note: str = "Medical certificate needed after 2 days.") -> ChatResponse:
    return ChatResponse(
        request_id="req-1",
        session_id="s1",
        route="rag",
        answer=f"{query_note} [leave-and-wfh-policy.md:1]",
        abstained=False,
        citations=[Citation(tag="[leave-and-wfh-policy.md:1]", source="leave-and-wfh-policy.md", page=1)],
        telemetry=TelemetryMetrics(request_id="req-1", route="rag"),
    )


@pytest.mark.asyncio
async def test_exact_and_semantic_cache_hits_and_filter_isolation() -> None:
    settings = Settings(_env_file=None, redis_enabled=True, semantic_cache_threshold=0.80, llm_provider="mock")
    llm = DeterministicMockProvider(embedding_dimension=settings.embedding_dimension)
    fake_redis = FakeRedis()
    cache = SemanticCache(settings=settings, llm=llm, redis_client=fake_redis)  # type: ignore[arg-type]

    base_query = "When is a medical certificate required for sick leave?"
    await cache.store(
        query=base_query,
        metadata_filters={"category": "leave"},
        top_k=5,
        response=_sample_response(),
    )

    # 1. Exact cache hit
    exact = await cache.lookup(
        query="  when is a medical certificate required for sick leave? ",
        metadata_filters={"category": "leave"},
        top_k=5,
    )
    assert exact.hit_type == "exact"
    assert exact.response is not None

    # 2. Semantic cache hit for closely paraphrased query under same metadata filters
    semantic = await cache.lookup(
        query="When is a medical certificate needed for sick leave",
        metadata_filters={"category": "leave"},
        top_k=5,
    )
    assert semantic.hit_type == "semantic"
    assert semantic.similarity is not None and semantic.similarity >= 0.80

    # 3. Different metadata filter must NOT hit
    other_filter = await cache.lookup(
        query=base_query,
        metadata_filters={"category": "benefits"},
        top_k=5,
    )
    assert other_filter.hit_type == "none"


@pytest.mark.asyncio
async def test_ops_queries_bypass_cache_and_redis_outage_degrades_gracefully() -> None:
    settings = Settings(_env_file=None, redis_enabled=True, llm_provider="mock")
    llm = DeterministicMockProvider(embedding_dimension=settings.embedding_dimension)
    broken_redis = FakeRedis(fail_all=True)
    cache = SemanticCache(settings=settings, llm=llm, redis_client=broken_redis)  # type: ignore[arg-type]

    # Mutating/ops query always bypasses cache
    ops_lookup = await cache.lookup(query="Approve leave request #101 reviewed by priya-hr")
    assert ops_lookup.hit_type == "none"

    # Redis connection error degrades gracefully instead of crashing
    assert await cache.ping() is False
    miss = await cache.lookup(query="What is the annual leave carryover cap?")
    assert miss.hit_type == "none"

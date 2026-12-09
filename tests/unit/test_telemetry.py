"""Unit tests for per-query latency, token, cost estimation, and summary telemetry."""

from copilot.config import Settings
from copilot.telemetry.tracker import TelemetryTracker


def test_telemetry_cost_and_summary_metrics() -> None:
    settings = Settings(_env_file=None, llm_provider="openai", openai_chat_model="gpt-4o-mini")
    tracker = TelemetryTracker(settings)

    m1 = tracker.build_metrics(
        request_id="r1",
        route="rag",
        cache_hit="none",
        prompt_tokens=1000,
        completion_tokens=200,
        embedding_tokens=100,
        retrieval_ms=12.4,
        rerank_ms=8.1,
        total_ms=120.0,
    )
    assert m1.total_tokens == 1300
    assert m1.estimated_cost_usd > 0.0

    m2 = tracker.build_metrics(
        request_id="r2",
        route="rag",
        cache_hit="semantic",
        cache_similarity=0.97,
        total_ms=15.0,
    )
    summary = tracker.summary()
    assert summary["total_requests"] == 2
    assert summary["cache_hit_rate"] == 0.5
    assert summary["route_counts"] == {"rag": 2}
    assert m2.cache_hit == "semantic"


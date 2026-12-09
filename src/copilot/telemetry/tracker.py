"""In-process telemetry aggregator tracking latency, token usage, cost, and cache hit rates."""

from __future__ import annotations

from collections import Counter, deque
from typing import Any

import numpy as np

from copilot.config import Settings
from copilot.schemas.chat import TelemetryMetrics


class TelemetryTracker:
    """Builds per-query TelemetryMetrics and maintains a rolling window for /api/v1/telemetry."""

    def __init__(self, settings: Settings, *, max_history: int = 200) -> None:
        self.settings = settings
        self._history: deque[TelemetryMetrics] = deque(maxlen=max_history)

    def build_metrics(
        self,
        *,
        request_id: str,
        route: str,
        cache_hit: str = "none",
        cache_similarity: float | None = None,
        step_count: int = 0,
        retry_count: int = 0,
        abstained: bool = False,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        embedding_tokens: int = 0,
        cache_ms: float = 0.0,
        retrieval_ms: float = 0.0,
        rerank_ms: float = 0.0,
        mcp_ms: float = 0.0,
        verification_ms: float = 0.0,
        llm_ms: float = 0.0,
        total_ms: float = 0.0,
    ) -> TelemetryMetrics:
        total_tokens = prompt_tokens + completion_tokens + embedding_tokens
        cost = self.settings.estimate_cost_usd(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            embedding_tokens=embedding_tokens,
        )
        metrics = TelemetryMetrics(
            request_id=request_id,
            route=route,
            cache_hit=cache_hit,  # type: ignore[arg-type]
            cache_similarity=cache_similarity,
            step_count=step_count,
            retry_count=retry_count,
            abstained=abstained,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            embedding_tokens=embedding_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=cost,
            cache_ms=round(cache_ms, 2),
            retrieval_ms=round(retrieval_ms, 2),
            rerank_ms=round(rerank_ms, 2),
            mcp_ms=round(mcp_ms, 2),
            verification_ms=round(verification_ms, 2),
            llm_ms=round(llm_ms, 2),
            total_ms=round(total_ms, 2),
        )
        self._history.append(metrics)
        return metrics

    def summary(self) -> dict[str, Any]:
        items = list(self._history)
        if not items:
            return {
                "total_requests": 0,
                "cache_hit_rate": 0.0,
                "abstention_rate": 0.0,
                "avg_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "total_tokens": 0,
                "total_estimated_cost_usd": 0.0,
                "route_counts": {},
                "recent": [],
            }

        latencies = [m.total_ms for m in items]
        hits = sum(1 for m in items if m.cache_hit != "none")
        abstentions = sum(1 for m in items if m.abstained)
        routes = dict(Counter(m.route for m in items))
        return {
            "total_requests": len(items),
            "cache_hit_rate": round(hits / len(items), 4),
            "abstention_rate": round(abstentions / len(items), 4),
            "avg_latency_ms": round(float(np.mean(latencies)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
            "total_tokens": sum(m.total_tokens for m in items),
            "total_estimated_cost_usd": round(sum(m.estimated_cost_usd for m in items), 6),
            "route_counts": routes,
            "recent": [m.model_dump() for m in list(reversed(items))[:10]],
        }


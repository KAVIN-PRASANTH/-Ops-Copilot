"""Integration tests for FastAPI REST endpoints, SSE streaming, and Redis caching."""

import json

import httpx
import pytest

from copilot.schemas.chat import ABSTENTION_TEXT


def _parse_sse_events(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw.strip().split("\n\n"):
        evt_name = ""
        data_str = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                evt_name = line[6:].strip()
            elif line.startswith("data:"):
                data_str = line[5:].strip()
        if evt_name and data_str:
            events.append((evt_name, json.loads(data_str)))
    return events


@pytest.mark.asyncio
async def test_health_documents_and_cached_chat_flow(async_client: httpx.AsyncClient) -> None:
    health = await async_client.get("/health")
    assert health.status_code == 200
    h_data = health.json()
    assert h_data["status"] == "ok"
    assert h_data["documents_indexed"] == 4

    # First RAG query misses cache and populates Redis
    r1 = await async_client.post(
        "/api/v1/chat",
        json={
            "query": "How do we mitigate payments-api pgpool saturation?",
            "metadata_filters": {"service": "payments-api"},
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["route"] == "rag"
    assert d1["abstained"] is False
    assert d1["telemetry"]["cache_hit"] == "none"
    assert any(c["tag"] == "[incident-runbook.md:1]" for c in d1["citations"])

    # Second identical query hits Redis exact cache
    r2 = await async_client.post(
        "/api/v1/chat",
        json={
            "query": "How do we mitigate payments-api pgpool saturation?",
            "metadata_filters": {"service": "payments-api"},
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["telemetry"]["cache_hit"] == "exact"

    # Out-of-domain query abstains cleanly
    r_ood = await async_client.post(
        "/api/v1/chat",
        json={"query": "What is the office cafeteria vegan pizza menu?"},
    )
    assert r_ood.status_code == 200
    assert r_ood.json()["abstained"] is True
    assert r_ood.json()["answer"] == ABSTENTION_TEXT


@pytest.mark.asyncio
async def test_sse_streaming_hybrid_and_mutating_verification_events(
    async_client: httpx.AsyncClient,
) -> None:
    resp = await async_client.post(
        "/api/v1/chat/stream",
        json={
            "query": "Acknowledge incident #101 and assign owner bob-oncall",
            "use_cache": False,
        },
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["Content-Type"]

    events = _parse_sse_events(resp.text)
    event_names = [name for name, _ in events]
    assert "step" in event_names
    assert "tool_call" in event_names
    assert "verification" in event_names
    assert "token" in event_names
    assert "telemetry" in event_names
    assert event_names[-1] == "done"

    ver_payloads = [payload["data"] for name, payload in events if name == "verification"]
    assert ver_payloads[0]["passed"] is True
    assert ver_payloads[0]["actual_state"]["owner"] == "bob-oncall"

    # Telemetry summary reflects executed queries
    tel = await async_client.get("/api/v1/telemetry")
    assert tel.status_code == 200
    assert tel.json()["total_requests"] >= 1


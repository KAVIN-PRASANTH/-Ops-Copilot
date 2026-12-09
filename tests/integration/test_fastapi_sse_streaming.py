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
    assert h_data["documents_indexed"] >= 2

    # First RAG query misses cache and populates Redis
    r1 = await async_client.post(
        "/api/v1/chat",
        json={
            "session_id": "cache-user-1",
            "query": "When is a doctor medical certificate required for sick leave?",
            "metadata_filters": {"category": "leave"},
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["route"] == "rag"
    assert d1["abstained"] is False
    assert d1["telemetry"]["cache_hit"] == "none"
    assert any(c["tag"] == "[leave-and-wfh-policy.md:1]" for c in d1["citations"])

    # Second identical query from a new session hits Redis exact cache
    r2 = await async_client.post(
        "/api/v1/chat",
        json={
            "session_id": "cache-user-2",
            "query": "When is a doctor medical certificate required for sick leave?",
            "metadata_filters": {"category": "leave"},
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["telemetry"]["cache_hit"] == "exact"

    # Out-of-domain query abstains cleanly
    r_ood = await async_client.post(
        "/api/v1/chat",
        json={
            "session_id": "ood-user",
            "query": "What is the office cafeteria vegan pizza menu?",
        },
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
            "query": "Approve leave request #101 reviewed by bob-hr",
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
    assert ver_payloads[0]["actual_state"]["reviewed_by"] == "bob-hr"

    # Telemetry summary reflects executed queries
    tel = await async_client.get("/api/v1/telemetry")
    assert tel.status_code == 200
    assert tel.json()["total_requests"] >= 1


@pytest.mark.asyncio
async def test_multi_turn_session_history_and_followup_rewriting(
    async_client: httpx.AsyncClient,
) -> None:
    sid = "sess-multi-test"

    # Turn 1: initial question about sick leave policy
    t1 = await async_client.post(
        "/api/v1/chat",
        json={
            "session_id": sid,
            "query": "When is a doctor medical certificate required for sick leave?",
        },
    )
    assert t1.status_code == 200
    assert t1.json()["abstained"] is False

    # Turn 2: pronoun follow-up without repeating "sick leave"
    t2_stream = await async_client.post(
        "/api/v1/chat/stream",
        json={
            "session_id": sid,
            "query": "How many days per year do full-time employees accrue for it?",
        },
    )
    assert t2_stream.status_code == 200
    events = _parse_sse_events(t2_stream.text)
    step_nodes = [p["data"].get("node") for n, p in events if n == "step"]
    assert "rewrite_query" in step_nodes
    rewrite_details = [
        p["data"].get("detail", "")
        for n, p in events
        if n == "step" and p["data"].get("node") == "rewrite_query"
    ]
    assert "sick leave" in rewrite_details[0].lower()

    cits = [p["data"]["citations"] for n, p in events if n == "citations"][0]
    assert any(c["tag"] == "[leave-and-wfh-policy.md:1]" for c in cits)

    # Session history contains 2 user + 2 assistant messages
    hist = await async_client.get(f"/api/v1/sessions/{sid}/history")
    assert hist.status_code == 200
    assert hist.json()["count"] == 4
    assert [m["role"] for m in hist.json()["messages"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]

    # Deleting session resets conversation cleanly
    cleared = await async_client.delete(f"/api/v1/sessions/{sid}")
    assert cleared.status_code == 200
    assert cleared.json()["deleted_messages"] == 4


"""Integration tests for the Streamable HTTP MCP server (POST /mcp) and SQL parameterization."""

import json

import httpx
import pytest


@pytest.mark.asyncio
async def test_mcp_initialize_list_and_call_json_and_sse(async_client: httpx.AsyncClient) -> None:
    # 1. Initialize handshake returns Mcp-Session-Id
    init_resp = await async_client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": "init-1",
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
        },
        headers={"Accept": "application/json"},
    )
    assert init_resp.status_code == 200
    session_id = init_resp.headers.get("Mcp-Session-Id")
    assert session_id

    # 2. tools/list returns all 6 read/write SQL tools with JSON schemas
    list_resp = await async_client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": "list-1", "method": "tools/list", "params": {}},
        headers={"Mcp-Session-Id": session_id, "Accept": "application/json"},
    )
    assert list_resp.status_code == 200
    tools = list_resp.json()["result"]["tools"]
    tool_names = {t["name"] for t in tools}
    assert {
        "list_incidents",
        "get_service_health",
        "get_deployment_history",
        "create_incident",
        "update_incident_status",
        "acknowledge_alert",
    } <= tool_names

    # 3. tools/call over Streamable HTTP SSE (Accept: text/event-stream)
    sse_resp = await async_client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": "call-1",
            "method": "tools/call",
            "params": {"name": "get_service_health", "arguments": {"service_name": "payments-api"}},
        },
        headers={"Mcp-Session-Id": session_id, "Accept": "text/event-stream"},
    )
    assert sse_resp.status_code == 200
    assert "text/event-stream" in sse_resp.headers["Content-Type"]
    assert "notifications/progress" in sse_resp.text
    assert "payments-api" in sse_resp.text

    # 4. Reject SQL-injection attempt via Pydantic input schema validation
    bad_resp = await async_client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": "call-sqli",
            "method": "tools/call",
            "params": {
                "name": "get_service_health",
                "arguments": {"service_name": "payments-api; DROP TABLE incidents;"},
            },
        },
        headers={"Mcp-Session-Id": session_id, "Accept": "application/json"},
    )
    assert bad_resp.status_code == 200
    payload = bad_resp.json()["result"]
    assert payload["isError"] is True
    parsed = json.loads(payload["content"][0]["text"])
    assert "Invalid tool arguments" in parsed["error"]


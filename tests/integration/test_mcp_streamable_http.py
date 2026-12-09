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
        "list_employees",
        "get_employee",
        "list_leave_requests",
        "get_leave_request",
        "create_leave_request",
        "update_leave_status",
    } <= tool_names

    # 3. tools/call over Streamable HTTP SSE (Accept: text/event-stream)
    sse_resp = await async_client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": "call-1",
            "method": "tools/call",
            "params": {"name": "get_leave_request", "arguments": {"request_id": 101}},
        },
        headers={"Mcp-Session-Id": session_id, "Accept": "text/event-stream"},
    )
    assert sse_resp.status_code == 200
    assert "text/event-stream" in sse_resp.headers["Content-Type"]
    assert "notifications/progress" in sse_resp.text
    assert "Priya Sharma" in sse_resp.text

    # 4. Reject SQL-injection / invalid filter input via Pydantic input schema validation
    bad_resp = await async_client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": "call-sqli",
            "method": "tools/call",
            "params": {
                "name": "get_employee",
                "arguments": {"employee_name": "Priya; DROP TABLE employees;"},
            },
        },
        headers={"Mcp-Session-Id": session_id, "Accept": "application/json"},
    )
    assert bad_resp.status_code == 200
    payload = bad_resp.json()["result"]
    assert payload["isError"] is True
    parsed = json.loads(payload["content"][0]["text"])
    assert "Invalid tool arguments" in parsed["error"]


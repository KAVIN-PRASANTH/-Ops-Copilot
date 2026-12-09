"""Streamable HTTP MCP Client communicating with POST /mcp over JSON-RPC 2.0 + SSE."""

from __future__ import annotations

import json
import uuid
from typing import Any

import httpx

from copilot.schemas.mcp import MCPToolCallResult, MCPToolDefinition


class StreamableHTTPMCPClient:
    """Async MCP client supporting both live HTTP endpoints and FastAPI ASGITransport."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.endpoint_url = endpoint_url
        self._transport = transport
        self._timeout = timeout_seconds
        self.session_id: str | None = None
        self._initialized = False

    def _build_client(self) -> httpx.AsyncClient:
        if self._transport is not None:
            return httpx.AsyncClient(transport=self._transport, timeout=self._timeout)
        return httpx.AsyncClient(timeout=self._timeout)

    def _headers(self, *, accept: str = "application/json, text/event-stream") -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": accept,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    @staticmethod
    def _parse_sse_json_rpc(raw_sse: str, request_id: str) -> dict[str, Any]:
        """Extract the matching JSON-RPC response message from an SSE response body."""
        last_payload: dict[str, Any] | None = None
        for block in raw_sse.strip().split("\n\n"):
            data_lines = [
                line[5:].strip() for line in block.splitlines() if line.startswith("data:")
            ]
            if not data_lines:
                continue
            payload = json.loads("\n".join(data_lines))
            last_payload = payload
            if payload.get("id") == request_id:
                return payload
        if last_payload is not None:
            return last_payload
        raise ValueError("Empty SSE response from MCP server")

    async def initialize(self) -> None:
        if self._initialized:
            return
        req_id = f"init-{uuid.uuid4().hex[:8]}"
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "langgraph-ops-agent", "version": "1.0.0"},
            },
        }
        async with self._build_client() as client:
            resp = await client.post(
                self.endpoint_url,
                json=payload,
                headers=self._headers(accept="application/json"),
            )
            resp.raise_for_status()
            self.session_id = resp.headers.get("Mcp-Session-Id") or self.session_id
            await client.post(
                self.endpoint_url,
                json={"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                headers=self._headers(accept="application/json"),
            )
        self._initialized = True

    async def list_tools(self) -> list[MCPToolDefinition]:
        await self.initialize()
        req_id = f"list-{uuid.uuid4().hex[:8]}"
        async with self._build_client() as client:
            resp = await client.post(
                self.endpoint_url,
                json={"jsonrpc": "2.0", "id": req_id, "method": "tools/list", "params": {}},
                headers=self._headers(accept="application/json"),
            )
            resp.raise_for_status()
            body = resp.json()
        tools_raw = body.get("result", {}).get("tools", [])
        return [
            MCPToolDefinition(
                name=t["name"],
                description=t.get("description", ""),
                inputSchema=t.get("inputSchema", {}),
                mutating=not t.get("annotations", {}).get("readOnlyHint", True),
            )
            for t in tools_raw
        ]

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        stream: bool = True,
    ) -> MCPToolCallResult:
        await self.initialize()
        req_id = f"call-{uuid.uuid4().hex[:8]}"
        accept = "text/event-stream, application/json" if stream else "application/json"
        rpc_payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
        async with self._build_client() as client:
            resp = await client.post(
                self.endpoint_url,
                json=rpc_payload,
                headers=self._headers(accept=accept),
            )
            resp.raise_for_status()
            content_type = resp.headers.get("Content-Type", "").lower()
            if "text/event-stream" in content_type:
                envelope = self._parse_sse_json_rpc(resp.text, req_id)
            else:
                envelope = resp.json()

        if envelope.get("error"):
            return MCPToolCallResult(
                tool_name=tool_name,
                arguments=arguments,
                success=False,
                error=envelope["error"].get("message", "Unknown MCP JSON-RPC error"),
            )

        result = envelope.get("result", {})
        structured = result.get("structuredContent")
        if structured:
            return MCPToolCallResult.model_validate(structured)

        text_blocks = result.get("content", [])
        if text_blocks and "text" in text_blocks[0]:
            return MCPToolCallResult.model_validate_json(text_blocks[0]["text"])

        return MCPToolCallResult(
            tool_name=tool_name,
            arguments=arguments,
            success=not result.get("isError", False),
            data=result,
        )


"""Streamable HTTP MCP server endpoint (POST /mcp) implementing JSON-RPC 2.0 over HTTP/SSE."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from copilot.mcp_server.tools import MCPToolRegistry
from copilot.schemas.mcp import MCPJsonRpcError, MCPJsonRpcRequest, MCPJsonRpcResponse

MCP_PROTOCOL_VERSION = "2025-03-26"


def _sse_frame(payload: dict[str, Any], event: str = "message") -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def create_mcp_router(registry: MCPToolRegistry) -> APIRouter:
    """Create a FastAPI APIRouter exposing a compliant Streamable HTTP MCP server at `/mcp`."""
    router = APIRouter(tags=["mcp"])
    sessions: set[str] = set()

    @router.get("/mcp")
    async def mcp_info() -> dict[str, Any]:
        """Discovery endpoint describing the Streamable HTTP MCP server."""
        return {
            "name": "enterprise-ops-mcp-server",
            "version": "1.0.0",
            "transport": "streamable-http",
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "endpoint": "POST /mcp",
            "tools": [t.name for t in registry.list_definitions()],
        }

    @router.delete("/mcp")
    async def mcp_close_session(request: Request) -> Response:
        session_id = request.headers.get("Mcp-Session-Id")
        if session_id:
            sessions.discard(session_id)
        return Response(status_code=204)

    @router.post("/mcp")
    async def mcp_endpoint(request: Request) -> Response:
        """Handle MCP Streamable HTTP JSON-RPC 2.0 calls (initialize, tools/list, tools/call)."""
        try:
            raw_body = await request.json()
            rpc_req = MCPJsonRpcRequest.model_validate(raw_body)
        except Exception as exc:
            err = MCPJsonRpcResponse(
                id=None,
                error=MCPJsonRpcError(code=-32700, message=f"Parse/validation error: {exc}"),
            )
            return JSONResponse(content=err.model_dump(exclude_none=True), status_code=400)

        # JSON-RPC notifications (no id) such as notifications/initialized
        if rpc_req.method == "notifications/initialized" or rpc_req.id is None:
            return Response(status_code=202)

        session_id = request.headers.get("Mcp-Session-Id")
        accept_header = request.headers.get("Accept", "application/json").lower()
        wants_sse = "text/event-stream" in accept_header

        if rpc_req.method == "initialize":
            session_id = session_id or str(uuid.uuid4())
            sessions.add(session_id)
            rpc_resp = MCPJsonRpcResponse(
                id=rpc_req.id,
                result={
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "enterprise-ops-mcp-server",
                        "version": "1.0.0",
                    },
                },
            )
            headers = {"Mcp-Session-Id": session_id}
            return JSONResponse(content=rpc_resp.model_dump(exclude_none=True), headers=headers)

        if rpc_req.method == "ping":
            rpc_resp = MCPJsonRpcResponse(id=rpc_req.id, result={})
            return JSONResponse(content=rpc_resp.model_dump(exclude_none=True))

        if rpc_req.method == "tools/list":
            tools_payload = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "inputSchema": tool.inputSchema,
                    "annotations": {"readOnlyHint": not tool.mutating},
                }
                for tool in registry.list_definitions()
            ]
            rpc_resp = MCPJsonRpcResponse(id=rpc_req.id, result={"tools": tools_payload})
            if wants_sse:
                return _stream_single_response(rpc_resp, session_id=session_id)
            return JSONResponse(content=rpc_resp.model_dump(exclude_none=True))

        if rpc_req.method == "tools/call":
            tool_name = str(rpc_req.params.get("name", ""))
            arguments = rpc_req.params.get("arguments") or {}
            if not isinstance(arguments, dict):
                err = MCPJsonRpcResponse(
                    id=rpc_req.id,
                    error=MCPJsonRpcError(code=-32602, message="`arguments` must be a JSON object"),
                )
                return JSONResponse(content=err.model_dump(exclude_none=True), status_code=400)

            result = await registry.execute(tool_name, arguments)
            mcp_result_payload = {
                "content": [
                    {
                        "type": "text",
                        "text": result.model_dump_json(),
                    }
                ],
                "structuredContent": result.model_dump(),
                "isError": not result.success,
            }
            rpc_resp = MCPJsonRpcResponse(id=rpc_req.id, result=mcp_result_payload)

            if wants_sse:
                return _stream_tool_response(rpc_resp, tool_name=tool_name, session_id=session_id)
            headers = {"Mcp-Session-Id": session_id} if session_id else {}
            return JSONResponse(content=rpc_resp.model_dump(exclude_none=True), headers=headers)

        err = MCPJsonRpcResponse(
            id=rpc_req.id,
            error=MCPJsonRpcError(code=-32601, message=f"Method not found: {rpc_req.method}"),
        )
        return JSONResponse(content=err.model_dump(exclude_none=True), status_code=404)

    return router


def _stream_single_response(
    rpc_resp: MCPJsonRpcResponse, *, session_id: str | None = None
) -> StreamingResponse:
    async def event_gen() -> AsyncIterator[str]:
        yield _sse_frame(rpc_resp.model_dump(exclude_none=True))

    headers = {"Mcp-Session-Id": session_id} if session_id else {}
    return StreamingResponse(event_gen(), media_type="text/event-stream", headers=headers)


def _stream_tool_response(
    rpc_resp: MCPJsonRpcResponse, *, tool_name: str, session_id: str | None = None
) -> StreamingResponse:
    """Emit MCP progress notification followed by the final JSON-RPC tool result over SSE."""

    async def event_gen() -> AsyncIterator[str]:
        progress_note = {
            "jsonrpc": "2.0",
            "method": "notifications/progress",
            "params": {"tool": tool_name, "progress": 1, "total": 1, "message": "SQL executed"},
        }
        yield _sse_frame(progress_note)
        yield _sse_frame(rpc_resp.model_dump(exclude_none=True))

    headers = {"Mcp-Session-Id": session_id} if session_id else {}
    return StreamingResponse(event_gen(), media_type="text/event-stream", headers=headers)

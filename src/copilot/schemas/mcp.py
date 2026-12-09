"""Schemas for Streamable HTTP MCP JSON-RPC 2.0 server, SQL tools, and verification."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class MCPJsonRpcRequest(BaseModel):
    """JSON-RPC 2.0 request envelope accepted by POST /mcp."""

    jsonrpc: Literal["2.0"] = "2.0"
    id: str | int | None = None
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


class MCPJsonRpcError(BaseModel):
    """JSON-RPC 2.0 error object."""

    code: int
    message: str
    data: Any | None = None


class MCPJsonRpcResponse(BaseModel):
    """JSON-RPC 2.0 response envelope returned by POST /mcp."""

    jsonrpc: Literal["2.0"] = "2.0"
    id: str | int | None = None
    result: Any | None = None
    error: MCPJsonRpcError | None = None


class MCPToolDefinition(BaseModel):
    """MCP tool descriptor exposed via tools/list."""

    name: str
    description: str
    inputSchema: dict[str, Any]
    mutating: bool = False


class StateVerificationResult(BaseModel):
    """Result of post-action SQL state-verification assertion."""

    passed: bool
    tool_name: str
    entity_type: str
    entity_id: str | int
    expected_state: dict[str, Any]
    actual_state: dict[str, Any]
    assertion_message: str


class MCPToolCallResult(BaseModel):
    """Normalized execution result from an MCP tool invocation."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    success: bool
    mutating: bool = False
    data: Any = None
    error: str | None = None
    expected_post_state: dict[str, Any] | None = None
    verification: StateVerificationResult | None = None
    latency_ms: float = 0.0


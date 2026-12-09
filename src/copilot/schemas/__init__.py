"""Shared Pydantic v2 schemas across Copilot layers."""

from copilot.schemas.chat import (
    ChatRequest,
    ChatResponse,
    Citation,
    SSEEvent,
    TelemetryMetrics,
)
from copilot.schemas.evals import (
    EvalCase,
    EvalReport,
    FaithfulnessJudgeResult,
    RetrievalEvalMetrics,
    ToolAccuracyMetrics,
)
from copilot.schemas.ingestion import (
    DocumentChunk,
    DocumentMetadata,
    IngestionFileResult,
    IngestionResult,
)
from copilot.schemas.mcp import (
    MCPJsonRpcError,
    MCPJsonRpcRequest,
    MCPJsonRpcResponse,
    MCPToolCallResult,
    MCPToolDefinition,
    StateVerificationResult,
)

__all__ = [
    "ChatRequest",
    "ChatResponse",
    "Citation",
    "DocumentChunk",
    "DocumentMetadata",
    "EvalCase",
    "EvalReport",
    "FaithfulnessJudgeResult",
    "IngestionFileResult",
    "IngestionResult",
    "MCPJsonRpcError",
    "MCPJsonRpcRequest",
    "MCPJsonRpcResponse",
    "MCPToolCallResult",
    "MCPToolDefinition",
    "RetrievalEvalMetrics",
    "SSEEvent",
    "StateVerificationResult",
    "TelemetryMetrics",
    "ToolAccuracyMetrics",
]


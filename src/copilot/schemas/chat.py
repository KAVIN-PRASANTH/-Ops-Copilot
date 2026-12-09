"""Schemas for Chat API, SSE streaming events, citations, and telemetry."""

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from copilot.schemas.mcp import MCPToolCallResult, StateVerificationResult

ABSTENTION_TEXT = "insufficient evidence in docs"


class Citation(BaseModel):
    """Grounded citation linking a statement back to an exact [source:page]."""

    tag: str = Field(..., description="Formatted as [source:page]")
    source: str
    page: int = Field(..., ge=1)
    section: str = "Overview"
    rerank_score: float | None = None
    snippet: str = ""


class TelemetryMetrics(BaseModel):
    """Per-query latency, token, cost, cache, and guardrail telemetry."""

    request_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    route: str = "unknown"
    cache_hit: Literal["none", "exact", "semantic"] = "none"
    cache_similarity: float | None = None
    step_count: int = 0
    retry_count: int = 0
    abstained: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    embedding_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    cache_ms: float = 0.0
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    mcp_ms: float = 0.0
    verification_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0


class ChatRequest(BaseModel):
    """Request payload for /api/v1/chat and /api/v1/chat/stream."""

    query: str = Field(..., min_length=1, max_length=4000)
    session_id: str = Field(default="default-session", max_length=128)
    metadata_filters: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional metadata pre-filter e.g. {'service': 'payments', 'doc_type': 'runbook'}",
    )
    use_cache: bool = True
    top_k: int | None = Field(default=None, ge=1, le=20)


class ChatResponse(BaseModel):
    """Full structured response returned by non-streaming chat endpoint."""

    request_id: str
    session_id: str
    route: str
    answer: str
    abstained: bool = False
    citations: list[Citation] = Field(default_factory=list)
    tool_calls: list[MCPToolCallResult] = Field(default_factory=list)
    state_verifications: list[StateVerificationResult] = Field(default_factory=list)
    steps: list[str] = Field(default_factory=list)
    telemetry: TelemetryMetrics


class SSEEvent(BaseModel):
    """Typed envelope serialized onto FastAPI Server-Sent Events stream."""

    event: Literal[
        "step",
        "retrieval",
        "tool_call",
        "verification",
        "token",
        "replace",
        "citations",
        "telemetry",
        "done",
        "error",
    ]
    data: dict[str, Any]

    def encode(self) -> str:
        """Encode as valid SSE wire text (`event: ...\\ndata: ...\\n\\n`)."""
        return f"event: {self.event}\ndata: {self.model_dump_json()}\n\n"


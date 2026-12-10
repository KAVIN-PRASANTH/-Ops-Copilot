"""Typed LangGraph AgentState shared across workflow nodes."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from copilot.schemas.chat import Citation
from copilot.schemas.ingestion import DocumentChunk
from copilot.schemas.mcp import MCPToolCallResult, StateVerificationResult


class AgentState(TypedDict, total=False):
    """Mutable state flowing through the LangGraph StateGraph."""

    # Request inputs
    request_id: str
    session_id: str
    query: str
    effective_query: str
    chat_history: list[dict[str, str]]
    metadata_filters: dict[str, Any]
    top_k: int
    max_steps: int
    max_retries: int
    enable_sql_state_verification: bool
    defer_llm_generation: bool

    # Routing & control-flow guardrails
    route: Literal["rag", "mcp_ops", "hybrid"]
    planned_tools: list[dict[str, Any]]
    pending_tool_idx: int
    step_count: int
    retry_count: int
    replan_round: int
    max_replan_rounds: int
    needs_more_planning: bool
    needs_tool_retry: bool
    guardrail_halted: bool
    steps: list[str]

    # Hybrid RAG state
    retrieved_chunks: list[DocumentChunk]
    retrieval_confident: bool
    top_rerank_score: float

    # MCP execution & post-action SQL state verification
    tool_calls: list[MCPToolCallResult]
    last_tool_call: MCPToolCallResult | None
    state_verifications: list[StateVerificationResult]

    # Grounded synthesis & citations
    answer: str
    abstained: bool
    citations: list[Citation]
    llm_messages: list[dict[str, str]]

    # Stage latency & token telemetry
    prompt_tokens: int
    completion_tokens: int
    embedding_tokens: int
    retrieval_ms: float
    rerank_ms: float
    mcp_ms: float
    verification_ms: float
    llm_ms: float


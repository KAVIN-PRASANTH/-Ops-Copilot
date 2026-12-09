"""Schemas for automated regression evaluation (Recall@K, Faithfulness, Tool Accuracy)."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class ExpectedCitation(BaseModel):
    """Ground-truth citation target for retrieval evaluation."""

    source: str
    page: int | None = None


class EvalCase(BaseModel):
    """Single golden test case in evals/dataset.json."""

    id: str
    category: Literal["rag", "abstention", "mcp_read", "mcp_write", "hybrid"]
    query: str
    metadata_filters: dict[str, Any] = Field(default_factory=dict)
    expected_route: str
    expected_citations: list[ExpectedCitation] = Field(default_factory=list)
    expect_abstention: bool = False
    expected_tools: list[str] = Field(default_factory=list)
    expected_tool_args_subset: dict[str, Any] = Field(default_factory=dict)
    expect_state_verification_pass: bool = False
    expected_keywords: list[str] = Field(default_factory=list)


class RetrievalEvalMetrics(BaseModel):
    """Aggregated retrieval metrics across RAG evaluation cases."""

    cases_evaluated: int
    k: int
    recall_at_k: float
    mrr: float


class FaithfulnessJudgeResult(BaseModel):
    """Structured LLM-as-a-Judge evaluation of faithfulness and citation grounding."""

    case_id: str
    faithful: bool
    score: float = Field(..., ge=0.0, le=1.0)
    citation_valid: bool
    abstention_correct: bool
    reasoning: str


class ToolAccuracyMetrics(BaseModel):
    """Aggregated tool routing, execution, and state-verification accuracy."""

    cases_evaluated: int
    route_accuracy: float
    tool_call_accuracy: float
    state_verification_accuracy: float


class EvalCaseOutcome(BaseModel):
    """Full per-case trace for debugging failed evals."""

    case_id: str
    category: str
    passed: bool
    route_predicted: str
    route_expected: str
    recall_at_k: float | None = None
    faithfulness_score: float
    citation_valid: bool
    tool_accuracy: float | None = None
    state_verified: bool | None = None
    details: str = ""


class EvalReport(BaseModel):
    """Full automated regression evaluation report."""

    retrieval: RetrievalEvalMetrics
    avg_faithfulness: float
    abstention_accuracy: float
    tool_metrics: ToolAccuracyMetrics
    overall_passed: bool
    cases: list[EvalCaseOutcome] = Field(default_factory=list)


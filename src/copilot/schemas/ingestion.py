"""Schemas for document ingestion and hybrid retrieval."""

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Structured metadata used for pre-filtering before vector/BM25 fusion."""

    source: str = Field(..., description="Document filename or logical identifier")
    doc_type: str = Field(default="runbook", description="runbook | sop | policy | architecture")
    department: str = Field(default="platform", description="Owning engineering team")
    service: str = Field(default="general", description="Target service or subsystem")
    version: str = Field(default="1.0")
    extra: dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    """A single indexed text chunk with source, page number, and retrieval scores."""

    chunk_id: str
    source: str
    page: int = Field(..., ge=1, description="1-indexed PDF page or logical Markdown page")
    section: str = Field(default="Overview")
    chunk_index: int = Field(default=0, ge=0)
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = Field(default=None, exclude=True)

    # Populated during hybrid retrieval stages
    vector_score: float | None = None
    vector_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    @property
    def citation_tag(self) -> str:
        """Canonical inline citation format enforced by the agent."""
        return f"[{self.source}:{self.page}]"


class IngestionFileResult(BaseModel):
    """Per-file ingestion summary."""

    source: str
    pages_parsed: int
    chunks_created: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestionResult(BaseModel):
    """Response returned by the ingestion pipeline and API endpoint."""

    files_processed: int
    total_chunks: int
    embedding_tokens: int
    duration_ms: float
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    details: list[IngestionFileResult] = Field(default_factory=list)


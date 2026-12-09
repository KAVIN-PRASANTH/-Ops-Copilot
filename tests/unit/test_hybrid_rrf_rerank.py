"""Unit tests for metadata pre-filtering, BM25, pgvector, RRF, and cross-encoder reranking."""

from pathlib import Path

import pytest

from copilot.config import Settings
from copilot.db.repositories import InMemoryDocumentRepository
from copilot.ingestion.pipeline import IngestionPipeline
from copilot.providers.llm import DeterministicMockProvider
from copilot.providers.reranker import HeuristicCrossEncoderReranker
from copilot.retrieval.bm25 import BM25Retriever
from copilot.retrieval.hybrid_retriever import HybridRetriever
from copilot.retrieval.rrf import reciprocal_rank_fusion
from copilot.retrieval.vector_store import PgVectorRetriever
from copilot.schemas.ingestion import DocumentChunk


def test_reciprocal_rank_fusion_combines_ranks_correctly() -> None:
    c1 = DocumentChunk(chunk_id="a", source="doc.md", page=1, content="alpha", vector_rank=1)
    c2 = DocumentChunk(chunk_id="b", source="doc.md", page=2, content="beta", vector_rank=2)
    c2_bm25 = DocumentChunk(chunk_id="b", source="doc.md", page=2, content="beta", bm25_rank=1)
    c3_bm25 = DocumentChunk(chunk_id="c", source="doc.md", page=3, content="gamma", bm25_rank=2)

    fused = reciprocal_rank_fusion([c1, c2], [c2_bm25, c3_bm25], k=60, top_n=3)
    # Chunk 'b' appears in both lists (rank 2 dense + rank 1 bm25) -> highest RRF score
    assert fused[0].chunk_id == "b"
    expected_b = round(1 / 62 + 1 / 61, 6)
    assert fused[0].rrf_score == expected_b
    assert fused[0].vector_rank == 2
    assert fused[0].bm25_rank == 1


@pytest.mark.asyncio
async def test_hybrid_retriever_metadata_prefilter_and_abstention() -> None:
    settings = Settings(_env_file=None, database_backend="memory", llm_provider="mock", redis_enabled=False)
    doc_repo = InMemoryDocumentRepository()
    llm = DeterministicMockProvider(embedding_dimension=settings.embedding_dimension)
    pipeline = IngestionPipeline(doc_repo=doc_repo, llm=llm, settings=settings)

    docs_dir = Path(__file__).resolve().parents[2] / "data" / "docs"
    await pipeline.ingest_directory(docs_dir)

    retriever = HybridRetriever(
        vector_retriever=PgVectorRetriever(doc_repo=doc_repo, llm=llm, settings=settings),
        bm25_retriever=BM25Retriever(doc_repo=doc_repo),
        reranker=HeuristicCrossEncoderReranker(),
        settings=settings,
    )

    # Metadata pre-filter restricts results strictly to payments-api docs
    out = await retriever.retrieve(
        "How do we fix pgpool saturation and high p99 latency?",
        metadata_filters={"service": "payments-api"},
    )
    assert out.confident is True
    assert len(out.chunks) >= 1
    assert all(c.metadata.get("service") == "payments-api" for c in out.chunks)
    assert any(c.source == "incident-runbook.md" and c.page == 1 for c in out.chunks)

    # Completely out-of-domain query triggers low-confidence gate
    out_ood = await retriever.retrieve("What is the cafeteria vegan pizza recipe?")
    assert out_ood.confident is False
    assert out_ood.chunks == []


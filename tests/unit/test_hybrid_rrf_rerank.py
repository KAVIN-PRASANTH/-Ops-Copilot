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

    docs_dir = Path(__file__).resolve().parents[1] / "fixtures" / "docs"
    await pipeline.ingest_directory(docs_dir)

    retriever = HybridRetriever(
        vector_retriever=PgVectorRetriever(doc_repo=doc_repo, llm=llm, settings=settings),
        bm25_retriever=BM25Retriever(doc_repo=doc_repo),
        reranker=HeuristicCrossEncoderReranker(),
        settings=settings,
    )

    # Metadata pre-filter restricts results strictly to leave policy docs
    out = await retriever.retrieve(
        "When is a doctor medical certificate required for sick leave?",
        metadata_filters={"category": "leave"},
    )
    assert out.confident is True
    assert len(out.chunks) >= 1
    assert all(c.metadata.get("category") == "leave" for c in out.chunks)
    assert any(c.source == "leave-and-wfh-policy.md" and c.page == 1 for c in out.chunks)

    # Completely out-of-domain query triggers low-confidence gate
    out_ood = await retriever.retrieve("What is the cafeteria vegan pizza recipe?")
    assert out_ood.confident is False
    assert out_ood.chunks == []


@pytest.mark.asyncio
async def test_fuzzy_reranker_matches_minor_typos_without_breaking_abstention() -> None:
    reranker = HeuristicCrossEncoderReranker()
    chunk = DocumentChunk(
        chunk_id="architecture-guide..pdf::p1::c0",
        source="architecture-guide..pdf",
        page=1,
        section="Summary",
        content="Platform team built Hybrid RAG and LangGraph systems in Python.",
        rrf_score=0.032,
        vector_score=0.65,
    )
    typo_scored = await reranker.rerank("platfrm team langgrph", [chunk], top_k=1)
    assert (typo_scored[0].rerank_score or 0.0) >= 0.45

    ood_scored = await reranker.rerank("cafeteria vegan pizza", [chunk], top_k=1)
    assert (ood_scored[0].rerank_score or 0.0) < 0.25


@pytest.mark.asyncio
async def test_openai_reranker_safeguards_against_all_zero_moe_blip() -> None:
    from unittest.mock import AsyncMock, MagicMock

    from copilot.providers.llm import LLMResponse
    from copilot.providers.reranker import OpenAICrossEncoderReranker

    mock_llm = MagicMock()
    mock_llm.generate = AsyncMock(
        return_value=LLMResponse(
            text='{"scores": {"0": 0.0}}',
            prompt_tokens=10,
            completion_tokens=10,
            model="test",
        )
    )
    reranker = OpenAICrossEncoderReranker(mock_llm)
    chunk = DocumentChunk(
        chunk_id="architecture-guide..pdf::p1::c0",
        source="architecture-guide..pdf",
        page=1,
        section="Summary",
        content="Applied AI Engineer Python LLM Systems annual leave handbook",
        rrf_score=0.031,
        vector_score=0.22,
    )
    typo_res = await reranker.rerank("what is the prmary role of enginer", [chunk], top_k=1)
    assert (typo_res[0].rerank_score or 0.0) >= 0.28

    ood_res = await reranker.rerank("cafeteria vegan pizza menu", [chunk], top_k=1)
    assert (ood_res[0].rerank_score or 0.0) == 0.0


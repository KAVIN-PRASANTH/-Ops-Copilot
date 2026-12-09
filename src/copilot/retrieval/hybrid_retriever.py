"""Full Hybrid RAG orchestrator: Pre-filter -> (Vector + BM25) -> RRF -> Rerank -> Gate."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from copilot.config import Settings
from copilot.providers.reranker import CrossEncoderReranker
from copilot.retrieval.bm25 import BM25Retriever
from copilot.retrieval.rrf import reciprocal_rank_fusion
from copilot.retrieval.vector_store import PgVectorRetriever
from copilot.schemas.ingestion import DocumentChunk


@dataclass(slots=True)
class RetrievalOutput:
    """Structured output returned by HybridRetriever with stage diagnostics."""

    chunks: list[DocumentChunk] = field(default_factory=list)
    top_score: float = 0.0
    confident: bool = False
    vector_count: int = 0
    bm25_count: int = 0
    fused_count: int = 0
    embedding_tokens: int = 0
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0


class HybridRetriever:
    """Combines pgvector HNSW cosine search and BM25 via RRF + Cross-Encoder Reranking."""

    def __init__(
        self,
        *,
        vector_retriever: PgVectorRetriever,
        bm25_retriever: BM25Retriever,
        reranker: CrossEncoderReranker,
        settings: Settings,
    ) -> None:
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.reranker = reranker
        self.settings = settings

    async def retrieve(
        self,
        query: str,
        *,
        metadata_filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> RetrievalOutput:
        t0 = time.perf_counter()

        # Execute dense pgvector and sparse BM25 concurrently over the same metadata slice
        (dense_results, emb_tokens), bm25_results = await asyncio.gather(
            self.vector_retriever.search(
                query,
                top_k=self.settings.vector_top_k,
                metadata_filters=metadata_filters,
            ),
            self.bm25_retriever.search(
                query,
                top_k=self.settings.bm25_top_k,
                metadata_filters=metadata_filters,
            ),
        )

        fused = reciprocal_rank_fusion(
            dense_results,
            bm25_results,
            k=self.settings.rrf_k,
            top_n=self.settings.rrf_top_n,
        )
        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t_rerank = time.perf_counter()
        final_top_k = top_k or self.settings.rerank_top_k
        reranked = await self.reranker.rerank(query, fused, top_k=final_top_k)
        rerank_ms = round((time.perf_counter() - t_rerank) * 1000.0, 2)

        top_score = max((c.rerank_score or 0.0 for c in reranked), default=0.0)
        confident = bool(reranked) and top_score >= self.settings.abstention_score_threshold

        # Keep only chunks above a tiny noise floor if confident, else empty for clean abstention
        filtered_chunks = (
            [c for c in reranked if (c.rerank_score or 0.0) >= self.settings.abstention_score_threshold * 0.6]
            if confident
            else []
        )

        return RetrievalOutput(
            chunks=filtered_chunks,
            top_score=round(top_score, 4),
            confident=confident,
            vector_count=len(dense_results),
            bm25_count=len(bm25_results),
            fused_count=len(fused),
            embedding_tokens=emb_tokens,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
        )


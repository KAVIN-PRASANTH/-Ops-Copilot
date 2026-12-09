"""Reciprocal Rank Fusion (RRF) for merging dense vector and lexical BM25 rankings."""

from __future__ import annotations

from copilot.schemas.ingestion import DocumentChunk


def reciprocal_rank_fusion(
    dense_results: list[DocumentChunk],
    bm25_results: list[DocumentChunk],
    *,
    k: int = 60,
    top_n: int = 10,
) -> list[DocumentChunk]:
    """Combine dense vector and BM25 rankings using Reciprocal Rank Fusion.

    Formula: RRF(d) = sum_{r in {dense, bm25}} 1 / (k + rank_r(d))
    """
    fused_map: dict[str, DocumentChunk] = {}
    rrf_scores: dict[str, float] = {}

    for rank, chunk in enumerate(dense_results, start=1):
        cid = chunk.chunk_id
        copied = fused_map.get(cid) or chunk.model_copy(deep=True)
        copied.vector_score = chunk.vector_score
        copied.vector_rank = chunk.vector_rank or rank
        fused_map[cid] = copied
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)

    for rank, chunk in enumerate(bm25_results, start=1):
        cid = chunk.chunk_id
        copied = fused_map.get(cid) or chunk.model_copy(deep=True)
        copied.bm25_score = chunk.bm25_score
        copied.bm25_rank = chunk.bm25_rank or rank
        fused_map[cid] = copied
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)

    ordered = sorted(
        fused_map.values(),
        key=lambda c: rrf_scores[c.chunk_id],
        reverse=True,
    )
    results: list[DocumentChunk] = []
    for chunk in ordered[:top_n]:
        chunk.rrf_score = round(rrf_scores[chunk.chunk_id], 6)
        results.append(chunk)
    return results


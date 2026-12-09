"""Hybrid RAG Retrieval Engine: pgvector HNSW + BM25 + RRF + Cross-Encoder Reranking."""

from copilot.retrieval.bm25 import BM25Retriever, tokenize_for_bm25
from copilot.retrieval.hybrid_retriever import HybridRetriever, RetrievalOutput
from copilot.retrieval.rrf import reciprocal_rank_fusion
from copilot.retrieval.vector_store import PgVectorRetriever

__all__ = [
    "BM25Retriever",
    "HybridRetriever",
    "PgVectorRetriever",
    "RetrievalOutput",
    "reciprocal_rank_fusion",
    "tokenize_for_bm25",
]


"""BM25 lexical retriever with metadata pre-filtering."""

from __future__ import annotations

import math
import re
from typing import Any

from rank_bm25 import BM25Okapi

from copilot.db.repositories import DocumentRepository
from copilot.schemas.ingestion import DocumentChunk

_BM25_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize technical text preserving both compound identifiers and sub-tokens.

    For example, 'payments-api' yields ['payments-api', 'payments', 'api'] so exact
    service names and natural language subwords both match during lexical retrieval.
    """
    tokens: list[str] = []
    for raw in _BM25_TOKEN_RE.findall(text.lower()):
        tokens.append(raw)
        parts = [p for p in re.split(r"[\-_.]", raw) if p]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


class BM25Retriever:
    """Lexical BM25Okapi retriever over chunks matching optional metadata pre-filters."""

    def __init__(self, doc_repo: DocumentRepository) -> None:
        self.doc_repo = doc_repo

    async def search(
        self,
        query: str,
        *,
        top_k: int = 12,
        metadata_filters: dict[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        candidates = await self.doc_repo.get_chunks(metadata_filters=metadata_filters)
        if not candidates:
            return []

        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []

        corpus_tokens = [
            tokenize_for_bm25(f"{c.source} {c.section} {c.content}") for c in candidates
        ]
        bm25 = BM25Okapi(corpus_tokens)
        raw_scores = bm25.get_scores(q_tokens)

        # Handle tiny filtered corpora (e.g., 1-2 chunks) where BM25Okapi IDF can be <= 0
        q_set = set(q_tokens)
        scored: list[tuple[float, DocumentChunk]] = []
        for chunk, doc_toks, score in zip(candidates, corpus_tokens, raw_scores, strict=True):
            overlap = len(q_set & set(doc_toks))
            if overlap == 0:
                continue
            final_score = float(score)
            if final_score <= 0.0:
                # Fallback TF overlap score when IDF collapses on 1-2 chunk pre-filtered slice
                final_score = round(overlap / math.sqrt(max(1, len(doc_toks))), 6)
            scored.append((final_score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[DocumentChunk] = []
        for rank, (score, chunk) in enumerate(scored[:top_k], start=1):
            copied = chunk.model_copy(deep=True)
            copied.bm25_score = round(score, 6)
            copied.bm25_rank = rank
            results.append(copied)
        return results


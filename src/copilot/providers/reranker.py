"""Cross-encoder reranking stage for Hybrid RAG candidates."""

from __future__ import annotations

import asyncio
import json
import math
import re
from difflib import SequenceMatcher
from typing import Protocol

from copilot.config import Settings
from copilot.providers.llm import LLMProvider
from copilot.schemas.ingestion import DocumentChunk

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "should", "the", "to", "what",
    "when", "where", "which", "who", "why", "with",
}
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*")


class CrossEncoderReranker(Protocol):
    async def rerank(
        self, query: str, chunks: list[DocumentChunk], *, top_k: int = 5
    ) -> list[DocumentChunk]: ...


class HeuristicCrossEncoderReranker:
    """Deterministic pairwise query-chunk cross-scorer for fast offline/CI execution.

    Scores exact & fuzzy term coverage (handling minor typos like 'kavinn' -> 'kavin'),
    contiguous bigram overlap, heading/service alignment, and dense+lexical RRF prior
    normalized to [0, 1]. Queries with near-zero relevance score below threshold.
    """

    FUZZY_RATIO_THRESHOLD = 0.78

    @staticmethod
    def _meaningful_terms(text: str) -> list[str]:
        tokens = _WORD_RE.findall(text.lower())
        expanded: list[str] = []
        for tok in tokens:
            if tok not in _STOPWORDS and len(tok) > 1:
                expanded.append(tok)
            for part in re.split(r"[\-_.]", tok):
                if part and part not in _STOPWORDS and len(part) > 1 and part != tok:
                    expanded.append(part)
        return expanded

    @classmethod
    def _term_match_weight(cls, q_term: str, doc_terms: set[str]) -> float:
        if q_term in doc_terms:
            return 1.0
        if len(q_term) < 4:
            return 0.0
        best_ratio = 0.0
        for d_term in doc_terms:
            if len(d_term) < 4 or abs(len(d_term) - len(q_term)) > 3:
                continue
            ratio = SequenceMatcher(None, q_term, d_term).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
        if best_ratio >= cls.FUZZY_RATIO_THRESHOLD:
            return round(best_ratio * 0.9, 3)
        return 0.0

    def score_pair(self, query: str, chunk: DocumentChunk) -> float:
        q_terms = self._meaningful_terms(query)
        if not q_terms:
            return 0.0
        q_unique = set(q_terms)

        doc_text = f"{chunk.section} {chunk.source} {chunk.content}".lower()
        doc_terms = set(self._meaningful_terms(doc_text))

        # 1. Exact + fuzzy term coverage ratio
        total_weight = sum(self._term_match_weight(qt, doc_terms) for qt in q_unique)
        coverage = total_weight / len(q_unique)

        # 2. Exact phrase / bigram proximity boost
        q_bigrams = {f"{q_terms[i]} {q_terms[i+1]}" for i in range(len(q_terms) - 1)}
        bigram_hits = sum(1 for bg in q_bigrams if bg in doc_text)
        bigram_boost = (bigram_hits / max(1, len(q_bigrams))) * 0.25 if q_bigrams else 0.0

        # 3. Prior from dense vector + RRF score
        rrf_prior = min(1.0, (chunk.rrf_score or 0.0) * 25.0) * 0.15
        vector_prior = max(0.0, chunk.vector_score or 0.0) * 0.15

        if coverage == 0.0:
            # Strict relevance floor: zero lexical/fuzzy match stays below threshold
            return round(min(0.18, vector_prior * 0.8), 4)

        raw = 0.62 * coverage + bigram_boost + rrf_prior + vector_prior
        return round(min(1.0, max(0.0, raw)), 4)

    async def rerank(
        self, query: str, chunks: list[DocumentChunk], *, top_k: int = 5
    ) -> list[DocumentChunk]:
        scored: list[DocumentChunk] = []
        for chunk in chunks:
            copied = chunk.model_copy(deep=True)
            copied.rerank_score = self.score_pair(query, copied)
            scored.append(copied)
        scored.sort(key=lambda c: (c.rerank_score or 0.0, c.rrf_score or 0.0), reverse=True)
        return scored[:top_k]


class HuggingFaceCrossEncoderReranker:
    """Real cross-encoder neural reranker powered by sentence-transformers (optional `ml` extra)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        try:
            from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. Install with `pip install .[ml]` "
                "or set RERANKER_BACKEND=heuristic."
            ) from exc
        self._model = CrossEncoder(model_name)

    def _predict_sync(self, pairs: list[tuple[str, str]]) -> list[float]:
        raw_scores = self._model.predict(pairs)
        return [round(1.0 / (1.0 + math.exp(-float(s))), 4) for s in raw_scores]

    async def rerank(
        self, query: str, chunks: list[DocumentChunk], *, top_k: int = 5
    ) -> list[DocumentChunk]:
        if not chunks:
            return []
        pairs = [(query, f"[{c.source}:{c.page}] {c.section}\n{c.content}") for c in chunks]
        scores = await asyncio.to_thread(self._predict_sync, pairs)
        scored: list[DocumentChunk] = []
        for chunk, score in zip(chunks, scores, strict=True):
            copied = chunk.model_copy(deep=True)
            copied.rerank_score = score
            scored.append(copied)
        scored.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
        return scored[:top_k]


class OpenAICrossEncoderReranker:
    """LLM relevance reranker handling semantic intent, synonyms, and spelling typos."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm
        self._fallback = HeuristicCrossEncoderReranker()

    @staticmethod
    def _extract_json_scores(raw_text: str) -> dict[str, float]:
        match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
        if not match:
            raise ValueError("No JSON object found in reranker response")
        parsed = json.loads(match.group(0))
        return parsed.get("scores", {})

    async def rerank(
        self, query: str, chunks: list[DocumentChunk], *, top_k: int = 5
    ) -> list[DocumentChunk]:
        if not chunks:
            return []
        candidates_block = "\n\n".join(
            f"ID={i} [{c.source}:{c.page}] {c.content[:500]}" for i, c in enumerate(chunks)
        )
        prompt = (
            "You are a search relevance scorer. Score each candidate passage from 0.0 (unrelated) to 1.0 (relevant).\n"
            "IMPORTANT: Treat spelling typos, missing letters, or phonetic variations as valid matches "
            "(e.g., 'anual' matches 'annual', 'leav' matches 'leave', or misspelled employee/department names).\n"
            "A document header, summary, or title section directly answers high-level role or overview questions.\n"
            'Return strict JSON only: {"scores": {"0": 0.95, ...}}\n\n'
            f"Query: {query}\n\nCandidates:\n{candidates_block}"
        )
        try:
            resp = await self.llm.generate(
                [
                    {"role": "system", "content": "You are a precise relevance scoring engine."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=400,
            )
            score_map = self._extract_json_scores(resp.text)
            scored: list[DocumentChunk] = []
            for idx, chunk in enumerate(chunks):
                copied = chunk.model_copy(deep=True)
                copied.rerank_score = round(
                    max(0.0, min(1.0, float(score_map.get(str(idx), 0.0)))), 4
                )
                scored.append(copied)

            # Guard against rare MoE all-zero nondeterminism when lexical/fuzzy overlap exists
            if max((c.rerank_score or 0.0 for c in scored), default=0.0) == 0.0:
                heuristic_scored = await self._fallback.rerank(query, chunks, top_k=top_k)
                if max((c.rerank_score or 0.0 for c in heuristic_scored), default=0.0) >= 0.28:
                    return heuristic_scored

            scored.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
            return scored[:top_k]
        except Exception:
            return await self._fallback.rerank(query, chunks, top_k=top_k)


def build_reranker(settings: Settings, llm: LLMProvider) -> CrossEncoderReranker:
    """Construct reranker backend configured in settings."""
    if settings.reranker_backend == "cross_encoder":
        return HuggingFaceCrossEncoderReranker(settings.cross_encoder_model)
    if settings.reranker_backend == "openai":
        return OpenAICrossEncoderReranker(llm)
    return HeuristicCrossEncoderReranker()

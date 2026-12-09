"""Dense vector retriever backed by PostgreSQL + pgvector HNSW (or InMemory store)."""

from __future__ import annotations

from typing import Any

from copilot.config import Settings
from copilot.db.repositories import DocumentRepository
from copilot.providers.llm import LLMProvider
from copilot.schemas.ingestion import DocumentChunk


class PgVectorRetriever:
    """Embeds query and runs cosine similarity search with metadata pre-filtering."""

    def __init__(
        self,
        *,
        doc_repo: DocumentRepository,
        llm: LLMProvider,
        settings: Settings,
    ) -> None:
        self.doc_repo = doc_repo
        self.llm = llm
        self.settings = settings

    async def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        metadata_filters: dict[str, Any] | None = None,
    ) -> tuple[list[DocumentChunk], int]:
        vectors, emb_tokens = await self.llm.embed_texts([query])
        query_vec = vectors[0]
        chunks = await self.doc_repo.search_vector(
            query_vec,
            top_k=top_k or self.settings.vector_top_k,
            metadata_filters=metadata_filters,
            ef_search=self.settings.pgvector_hnsw_ef_search,
        )
        return chunks, emb_tokens


"""End-to-end document ingestion pipeline (Load -> Chunk -> Embed -> Upsert -> BM25 sync)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from copilot.config import Settings
from copilot.db.repositories import DocumentRepository
from copilot.ingestion.chunker import chunk_loaded_document
from copilot.ingestion.loaders import load_document
from copilot.providers.llm import LLMProvider
from copilot.schemas.ingestion import IngestionFileResult, IngestionResult


class IngestionPipeline:
    """Orchestrates technical PDF & Markdown ingestion into pgvector + metadata index."""

    SUPPORTED_SUFFIXES = {".md", ".markdown", ".pdf"}

    def __init__(
        self,
        *,
        doc_repo: DocumentRepository,
        llm: LLMProvider,
        settings: Settings,
        batch_size: int = 32,
    ) -> None:
        self.doc_repo = doc_repo
        self.llm = llm
        self.settings = settings
        self.batch_size = batch_size

    async def ingest_paths(
        self,
        paths: list[Path],
        *,
        metadata_overrides: dict[str, Any] | None = None,
    ) -> IngestionResult:
        t0 = time.perf_counter()
        details: list[IngestionFileResult] = []
        total_chunks = 0
        total_embedding_tokens = 0

        for path in paths:
            if not path.is_file() or path.suffix.lower() not in self.SUPPORTED_SUFFIXES:
                continue
            loaded = load_document(path, metadata_overrides=metadata_overrides)
            chunks = chunk_loaded_document(
                loaded,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )

            # Batch embed chunks to stay within API limits and worker memory caps
            for start in range(0, len(chunks), self.batch_size):
                batch = chunks[start : start + self.batch_size]
                texts = [f"[{c.source}:{c.page}] {c.section}\n{c.content}" for c in batch]
                vectors, tokens = await self.llm.embed_texts(texts, input_type="passage")
                total_embedding_tokens += tokens
                for chunk, vec in zip(batch, vectors, strict=True):
                    chunk.embedding = vec

            await self.doc_repo.upsert_document_and_chunks(
                source=loaded.source,
                metadata=loaded.metadata,
                page_count=len(loaded.pages),
                chunks=chunks,
            )
            total_chunks += len(chunks)
            details.append(
                IngestionFileResult(
                    source=loaded.source,
                    pages_parsed=len(loaded.pages),
                    chunks_created=len(chunks),
                    metadata=loaded.metadata,
                )
            )

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return IngestionResult(
            files_processed=len(details),
            total_chunks=total_chunks,
            embedding_tokens=total_embedding_tokens,
            duration_ms=duration_ms,
            details=details,
        )

    async def ingest_directory(
        self,
        directory: Path,
        *,
        metadata_overrides: dict[str, Any] | None = None,
    ) -> IngestionResult:
        if not directory.exists():
            raise FileNotFoundError(f"Ingestion directory not found: {directory}")
        files = sorted(
            p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in self.SUPPORTED_SUFFIXES
        )
        return await self.ingest_paths(files, metadata_overrides=metadata_overrides)


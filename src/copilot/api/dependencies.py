"""Dependency injection container wiring Postgres/Memory, Redis, RAG, MCP, and LangGraph."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import httpx
import redis.asyncio as aioredis
from fastapi import FastAPI

from copilot.agent.graph import CopilotAgentRunner
from copilot.cache.redis_cache import SemanticCache
from copilot.config import Settings
from copilot.db.migrations import bootstrap_postgres_schema
from copilot.db.pool import DatabaseManager
from copilot.db.repositories import (
    DocumentRepository,
    InMemoryDocumentRepository,
    InMemoryOpsRepository,
    InMemorySessionRepository,
    OpsRepository,
    PostgresDocumentRepository,
    PostgresOpsRepository,
    PostgresSessionRepository,
    SessionRepository,
)
from copilot.ingestion.pipeline import IngestionPipeline
from copilot.mcp_server.client import StreamableHTTPMCPClient
from copilot.mcp_server.tools import MCPToolRegistry
from copilot.providers.llm import LLMProvider, build_llm_provider
from copilot.providers.reranker import CrossEncoderReranker, build_reranker
from copilot.retrieval.bm25 import BM25Retriever
from copilot.retrieval.hybrid_retriever import HybridRetriever
from copilot.retrieval.vector_store import PgVectorRetriever
from copilot.telemetry.tracker import TelemetryTracker


@dataclass
class AppContainer:
    """Central service registry attached to `app.state.container`."""

    settings: Settings
    db_manager: DatabaseManager | None
    redis_client: aioredis.Redis | None
    doc_repo: DocumentRepository
    ops_repo: OpsRepository
    session_repo: SessionRepository
    llm: LLMProvider
    reranker: CrossEncoderReranker
    ingestion: IngestionPipeline
    retriever: HybridRetriever
    mcp_registry: MCPToolRegistry
    mcp_client: StreamableHTTPMCPClient
    agent: CopilotAgentRunner
    cache: SemanticCache
    telemetry: TelemetryTracker

    async def startup(self, *, auto_seed_docs: bool = True) -> None:
        if self.db_manager is not None:
            await self.db_manager.open()
            await bootstrap_postgres_schema(
                self.db_manager,
                embedding_dimension=self.settings.embedding_dimension,
            )

        if auto_seed_docs:
            existing = await self.doc_repo.list_documents()
            if not existing:
                default_docs_dir = Path(__file__).resolve().parents[3] / "data" / "docs"
                if default_docs_dir.exists():
                    await self.ingestion.ingest_directory(default_docs_dir)

    async def shutdown(self) -> None:
        if self.redis_client is not None:
            await self.redis_client.aclose()
        if self.db_manager is not None:
            await self.db_manager.close()


def build_container(
    settings: Settings,
    *,
    app: FastAPI | None = None,
    redis_client: aioredis.Redis | None = None,
    use_in_process_mcp: bool = True,
) -> AppContainer:
    """Assemble the complete application dependency graph."""
    db_manager: DatabaseManager | None = None
    doc_repo: DocumentRepository
    ops_repo: OpsRepository
    session_repo: SessionRepository

    if settings.database_backend == "postgres":
        db_manager = DatabaseManager(settings.database_url)
        doc_repo = PostgresDocumentRepository(db_manager)
        ops_repo = PostgresOpsRepository(db_manager)
        session_repo = PostgresSessionRepository(db_manager)
    else:
        doc_repo = InMemoryDocumentRepository()
        ops_repo = InMemoryOpsRepository()
        session_repo = InMemorySessionRepository()

    if redis_client is None and settings.redis_enabled:
        redis_client = aioredis.from_url(
            settings.redis_url,
            socket_connect_timeout=0.5,
            socket_timeout=0.5,
        )

    llm = build_llm_provider(settings)
    reranker = build_reranker(settings, llm)
    ingestion = IngestionPipeline(doc_repo=doc_repo, llm=llm, settings=settings)

    vector_retriever = PgVectorRetriever(doc_repo=doc_repo, llm=llm, settings=settings)
    bm25_retriever = BM25Retriever(doc_repo=doc_repo)
    retriever = HybridRetriever(
        vector_retriever=vector_retriever,
        bm25_retriever=bm25_retriever,
        reranker=reranker,
        settings=settings,
    )

    mcp_registry = MCPToolRegistry(ops_repo)

    # Route Streamable HTTP MCP calls over ASGI in-process transport when self-hosted
    transport = httpx.ASGITransport(app=app) if (app is not None and use_in_process_mcp) else None
    mcp_endpoint = "http://copilot.local/mcp" if transport is not None else settings.mcp_server_url
    mcp_client = StreamableHTTPMCPClient(endpoint_url=mcp_endpoint, transport=transport)

    agent = CopilotAgentRunner(
        settings=settings,
        llm=llm,
        retriever=retriever,
        mcp_client=mcp_client,
        ops_repo=ops_repo,
    )
    cache = SemanticCache(settings=settings, llm=llm, redis_client=redis_client)
    telemetry = TelemetryTracker(settings=settings)

    return AppContainer(
        settings=settings,
        db_manager=db_manager,
        redis_client=redis_client,
        doc_repo=doc_repo,
        ops_repo=ops_repo,
        session_repo=session_repo,
        llm=llm,
        reranker=reranker,
        ingestion=ingestion,
        retriever=retriever,
        mcp_registry=mcp_registry,
        mcp_client=mcp_client,
        agent=agent,
        cache=cache,
        telemetry=telemetry,
    )


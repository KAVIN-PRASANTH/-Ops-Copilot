"""FastAPI application factory assembling API routes, Streamable HTTP MCP (/mcp), and lifespan."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import redis.asyncio as aioredis
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from copilot.api.dependencies import build_container
from copilot.api.routes import create_api_router
from copilot.config import Settings, get_settings
from copilot.mcp_server.router import create_mcp_router


def create_app(
    settings: Settings | None = None,
    *,
    redis_client: aioredis.Redis | None = None,
    auto_seed_docs: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await app.state.container.startup(auto_seed_docs=auto_seed_docs)
        try:
            yield
        finally:
            await app.state.container.shutdown()

    app = FastAPI(
        title=resolved_settings.app_name,
        version="0.1.0",
        description=(
            "Enterprise Knowledge & Ops Copilot with Hybrid RAG (pgvector HNSW + BM25 + RRF + Rerank), "
            "Stateful LangGraph Agent, Streamable HTTP MCP Server (POST /mcp), Redis Semantic Cache, "
            "and SSE Streaming."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    container = build_container(
        resolved_settings,
        app=app,
        redis_client=redis_client,
        use_in_process_mcp=True,
    )
    app.state.container = container

    app.include_router(create_api_router())
    app.include_router(create_mcp_router(container.mcp_registry))
    return app


app = create_app()


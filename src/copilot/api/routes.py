"""FastAPI REST & SSE Streaming API routes for Copilot chat, ingestion, ops, and telemetry."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from copilot.agent.verification import validate_and_extract_citations
from copilot.api.dependencies import AppContainer
from copilot.schemas.chat import ABSTENTION_TEXT, ChatRequest, ChatResponse, Citation, SSEEvent
from copilot.schemas.ingestion import IngestionResult

_STATIC_INDEX = Path(__file__).resolve().parents[1] / "static" / "index.html"


class IngestRequest(BaseModel):
    directory: str | None = Field(
        default=None,
        description="Directory containing .md or .pdf files (defaults to data/docs)",
    )
    metadata_overrides: dict[str, Any] = Field(default_factory=dict)


def _get_container(request: Request) -> AppContainer:
    return request.app.state.container


def create_api_router() -> APIRouter:
    router = APIRouter()

    @router.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def demo_ui() -> HTMLResponse:
        if _STATIC_INDEX.exists():
            return HTMLResponse(_STATIC_INDEX.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>Enterprise Knowledge & Ops Copilot API</h1>")

    @router.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        c = _get_container(request)
        db_ok = await c.db_manager.ping() if c.db_manager is not None else True
        redis_ok = await c.cache.ping()
        docs = await c.doc_repo.list_documents()
        tools = c.mcp_registry.list_definitions()
        return {
            "status": "ok" if db_ok else "degraded",
            "environment": c.settings.app_env,
            "database_backend": c.settings.database_backend,
            "database_connected": db_ok,
            "redis_connected": redis_ok,
            "llm_provider": c.settings.llm_provider,
            "reranker_backend": c.settings.reranker_backend,
            "documents_indexed": len(docs),
            "mcp_tools_available": [t.name for t in tools],
        }

    @router.post("/api/v1/ingest", response_model=IngestionResult)
    async def ingest_docs(payload: IngestRequest, request: Request) -> IngestionResult:
        c = _get_container(request)
        target_dir = (
            Path(payload.directory)
            if payload.directory
            else Path(__file__).resolve().parents[3] / "data" / "docs"
        )
        if not target_dir.exists():
            raise HTTPException(status_code=404, detail=f"Directory not found: {target_dir}")
        result = await c.ingestion.ingest_directory(
            target_dir, metadata_overrides=payload.metadata_overrides or None
        )
        await c.cache.clear()
        return result

    @router.get("/api/v1/documents")
    async def list_documents(request: Request) -> dict[str, Any]:
        c = _get_container(request)
        docs = await c.doc_repo.list_documents()
        return {"count": len(docs), "documents": docs}

    @router.get("/api/v1/ops/employees")
    async def list_ops_employees(
        request: Request,
        department: str | None = None,
        employment_type: str | None = None,
    ) -> dict[str, Any]:
        c = _get_container(request)
        rows = await c.ops_repo.list_employees(
            department=department,
            employment_type=employment_type,
        )
        return {"count": len(rows), "employees": rows}

    @router.get("/api/v1/ops/leaves")
    async def list_ops_leaves(
        request: Request,
        status: str | None = None,
        department: str | None = None,
        leave_type: str | None = None,
    ) -> dict[str, Any]:
        c = _get_container(request)
        rows = await c.ops_repo.list_leave_requests(
            status=status,
            department=department,
            leave_type=leave_type,
        )
        return {"count": len(rows), "leave_requests": rows}

    @router.get("/api/v1/ops/leaves/{request_id}")
    async def get_ops_leave(request_id: int, request: Request) -> dict[str, Any]:
        c = _get_container(request)
        leave_req = await c.ops_repo.get_leave_request(request_id)
        if not leave_req:
            raise HTTPException(status_code=404, detail=f"Leave request #{request_id} not found")
        audit_entries = await c.ops_repo.list_audit_log(
            entity_type="leave_request",
            entity_id=str(request_id),
        )
        return {"leave_request": leave_req, "audit_entries": audit_entries}

    @router.get("/api/v1/ops/audit-log")
    async def get_ops_audit_log(request: Request, limit: int = 20) -> dict[str, Any]:
        c = _get_container(request)
        entries = await c.ops_repo.list_audit_log(limit=limit)
        return {"count": len(entries), "entries": entries}

    @router.get("/api/v1/telemetry")
    async def get_telemetry(request: Request) -> dict[str, Any]:
        c = _get_container(request)
        return c.telemetry.summary()

    @router.get("/api/v1/sessions")
    async def list_sessions(request: Request, limit: int = 20) -> dict[str, Any]:
        c = _get_container(request)
        sessions = await c.session_repo.list_sessions(limit=limit)
        return {"count": len(sessions), "sessions": sessions}

    @router.get("/api/v1/sessions/{session_id}/history")
    async def get_session_history(
        session_id: str, request: Request, limit: int = 20
    ) -> dict[str, Any]:
        c = _get_container(request)
        messages = await c.session_repo.get_history(session_id, limit=limit)
        return {"session_id": session_id, "count": len(messages), "messages": messages}

    @router.delete("/api/v1/sessions/{session_id}")
    async def clear_session_history(session_id: str, request: Request) -> dict[str, Any]:
        c = _get_container(request)
        deleted = await c.session_repo.clear_session(session_id)
        return {"session_id": session_id, "deleted_messages": deleted}

    @router.post("/api/v1/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        c = _get_container(request)
        t_start = time.perf_counter()
        request_id = f"req-{uuid.uuid4().hex[:12]}"
        chat_history = await c.session_repo.get_history(payload.session_id)

        cache_emb_tokens = 0
        cache_ms = 0.0
        if payload.use_cache and not chat_history:
            lookup = await c.cache.lookup(
                query=payload.query,
                metadata_filters=payload.metadata_filters,
                top_k=payload.top_k,
            )
            cache_emb_tokens = lookup.embedding_tokens
            cache_ms = lookup.latency_ms
            if lookup.response is not None:
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                cached_telemetry = c.telemetry.build_metrics(
                    request_id=request_id,
                    route=lookup.response.route,
                    cache_hit=lookup.hit_type,
                    cache_similarity=lookup.similarity,
                    step_count=0,
                    retry_count=0,
                    abstained=lookup.response.abstained,
                    embedding_tokens=cache_emb_tokens,
                    cache_ms=cache_ms,
                    total_ms=total_ms,
                )
                await c.session_repo.append_turn(
                    payload.session_id,
                    user_query=payload.query,
                    assistant_answer=lookup.response.answer,
                    route=lookup.response.route,
                )
                return ChatResponse(
                    request_id=request_id,
                    session_id=payload.session_id,
                    route=lookup.response.route,
                    answer=lookup.response.answer,
                    abstained=lookup.response.abstained,
                    citations=lookup.response.citations,
                    tool_calls=lookup.response.tool_calls,
                    state_verifications=lookup.response.state_verifications,
                    steps=[f"cache_hit ({lookup.hit_type}, sim={lookup.similarity})"],
                    telemetry=cached_telemetry,
                )

        final_state = await c.agent.run(
            request_id=request_id,
            session_id=payload.session_id,
            query=payload.query,
            chat_history=chat_history,
            metadata_filters=payload.metadata_filters,
            top_k=payload.top_k,
        )
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        tool_calls = final_state.get("tool_calls", [])
        verifications = final_state.get("state_verifications", [])

        telemetry = c.telemetry.build_metrics(
            request_id=request_id,
            route=final_state.get("route", "rag"),
            cache_hit="none",
            step_count=final_state.get("step_count", 0),
            retry_count=final_state.get("retry_count", 0),
            abstained=final_state.get("abstained", False),
            prompt_tokens=final_state.get("prompt_tokens", 0),
            completion_tokens=final_state.get("completion_tokens", 0),
            embedding_tokens=final_state.get("embedding_tokens", 0) + cache_emb_tokens,
            cache_ms=cache_ms,
            retrieval_ms=final_state.get("retrieval_ms", 0.0),
            rerank_ms=final_state.get("rerank_ms", 0.0),
            mcp_ms=final_state.get("mcp_ms", 0.0),
            verification_ms=final_state.get("verification_ms", 0.0),
            llm_ms=final_state.get("llm_ms", 0.0),
            total_ms=total_ms,
        )
        response = ChatResponse(
            request_id=request_id,
            session_id=payload.session_id,
            route=final_state.get("route", "rag"),
            answer=final_state.get("answer", ABSTENTION_TEXT),
            abstained=final_state.get("abstained", False),
            citations=final_state.get("citations", []),
            tool_calls=tool_calls,
            state_verifications=verifications,
            steps=final_state.get("steps", []),
            telemetry=telemetry,
        )
        await c.session_repo.append_turn(
            payload.session_id,
            user_query=payload.query,
            assistant_answer=response.answer,
            route=response.route,
        )
        if payload.use_cache and not chat_history:
            await c.cache.store(
                query=payload.query,
                metadata_filters=payload.metadata_filters,
                top_k=payload.top_k,
                response=response,
            )
        return response

    @router.post("/api/v1/chat/stream")
    async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
        """Stream LangGraph steps, retrieval, MCP tool calls, SQL verifications, and tokens over SSE."""
        c = _get_container(request)

        async def event_generator() -> AsyncIterator[str]:
            t_start = time.perf_counter()
            request_id = f"req-{uuid.uuid4().hex[:12]}"
            cache_emb_tokens = 0
            cache_ms = 0.0

            try:
                chat_history = await c.session_repo.get_history(payload.session_id)
                if payload.use_cache and not chat_history:
                    yield SSEEvent(
                        event="step",
                        data={"node": "cache_lookup", "message": "Checking Redis exact & semantic cache"},
                    ).encode()
                    lookup = await c.cache.lookup(
                        query=payload.query,
                        metadata_filters=payload.metadata_filters,
                        top_k=payload.top_k,
                    )
                    cache_emb_tokens = lookup.embedding_tokens
                    cache_ms = lookup.latency_ms
                    if lookup.response is not None:
                        cached = lookup.response
                        yield SSEEvent(
                            event="step",
                            data={
                                "node": "cache_hit",
                                "cache_hit": lookup.hit_type,
                                "similarity": lookup.similarity,
                            },
                        ).encode()
                        for word in cached.answer.split(" "):
                            yield SSEEvent(event="token", data={"token": f"{word} "}).encode()
                            await asyncio.sleep(0)
                        yield SSEEvent(
                            event="citations",
                            data={"citations": [cit.model_dump() for cit in cached.citations]},
                        ).encode()
                        await c.session_repo.append_turn(
                            payload.session_id,
                            user_query=payload.query,
                            assistant_answer=cached.answer,
                            route=cached.route,
                        )
                        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                        metrics = c.telemetry.build_metrics(
                            request_id=request_id,
                            route=cached.route,
                            cache_hit=lookup.hit_type,
                            cache_similarity=lookup.similarity,
                            abstained=cached.abstained,
                            embedding_tokens=cache_emb_tokens,
                            cache_ms=cache_ms,
                            total_ms=total_ms,
                        )
                        yield SSEEvent(event="telemetry", data=metrics.model_dump(mode="json")).encode()
                        yield SSEEvent(
                            event="done",
                            data={"request_id": request_id, "abstained": cached.abstained},
                        ).encode()
                        return

                # Run LangGraph nodes step-by-step and stream updates as SSE events
                accumulated: dict[str, Any] = {
                    "route": "rag",
                    "retrieved_chunks": [],
                    "retrieval_confident": False,
                    "tool_calls": [],
                    "state_verifications": [],
                    "citations": [],
                    "answer": "",
                    "abstained": False,
                    "step_count": 0,
                    "retry_count": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "embedding_tokens": 0,
                    "retrieval_ms": 0.0,
                    "rerank_ms": 0.0,
                    "mcp_ms": 0.0,
                    "verification_ms": 0.0,
                    "llm_ms": 0.0,
                    "steps": [],
                }

                async for node_name, delta in c.agent.stream_updates(
                    request_id=request_id,
                    session_id=payload.session_id,
                    query=payload.query,
                    chat_history=chat_history,
                    metadata_filters=payload.metadata_filters,
                    top_k=payload.top_k,
                    defer_llm_generation=c.settings.is_live_llm,
                ):
                    accumulated.update(delta)
                    yield SSEEvent(
                        event="step",
                        data={
                            "node": node_name,
                            "step_count": accumulated.get("step_count", 0),
                            "route": accumulated.get("route", "rag"),
                            "detail": (delta.get("steps") or [""])[-1] if delta.get("steps") else node_name,
                        },
                    ).encode()

                    if node_name == "retrieve_rag":
                        chunks = delta.get("retrieved_chunks", [])
                        yield SSEEvent(
                            event="retrieval",
                            data={
                                "confident": delta.get("retrieval_confident", False),
                                "top_score": delta.get("top_rerank_score", 0.0),
                                "chunks": [
                                    {
                                        "tag": ch.citation_tag,
                                        "section": ch.section,
                                        "rrf_score": ch.rrf_score,
                                        "rerank_score": ch.rerank_score,
                                    }
                                    for ch in chunks
                                ],
                            },
                        ).encode()

                    if node_name == "execute_mcp_tools" and delta.get("last_tool_call") is not None:
                        tc = delta["last_tool_call"]
                        yield SSEEvent(event="tool_call", data=tc.model_dump(mode="json")).encode()

                    if node_name == "verify_sql_state" and delta.get("state_verifications"):
                        latest_ver = delta["state_verifications"][-1]
                        yield SSEEvent(
                            event="verification",
                            data=latest_ver.model_dump(mode="json"),
                        ).encode()

                # Stream tokens live for non-abstained responses (or emit verified text)
                answer = accumulated.get("answer", ABSTENTION_TEXT)
                citations: list[Citation] = accumulated.get("citations", [])
                abstained = accumulated.get("abstained", False)

                if not abstained and c.settings.is_live_llm and accumulated.get("llm_messages"):
                    # Stream tokens once directly from live LLM and validate citations afterward
                    t_llm = time.perf_counter()
                    messages = accumulated["llm_messages"]
                    streamed_parts: list[str] = []
                    async for delta_tok in c.llm.stream_generate(messages):
                        if delta_tok.token:
                            streamed_parts.append(delta_tok.token)
                            yield SSEEvent(event="token", data={"token": delta_tok.token}).encode()
                        if delta_tok.done:
                            accumulated["prompt_tokens"] = delta_tok.prompt_tokens
                            accumulated["completion_tokens"] = delta_tok.completion_tokens
                    accumulated["llm_ms"] = round((time.perf_counter() - t_llm) * 1000.0, 2)
                    raw_streamed = "".join(streamed_parts)
                    answer, citations, abstained = validate_and_extract_citations(
                        answer=raw_streamed,
                        retrieved_chunks=accumulated.get("retrieved_chunks", []),
                        route=accumulated.get("route", "rag"),
                        retrieval_confident=accumulated.get("retrieval_confident", False),
                        has_tool_results=any(
                            tc.success for tc in accumulated.get("tool_calls", [])
                        ),
                    )
                    if abstained or answer != raw_streamed:
                        yield SSEEvent(event="replace", data={"answer": answer}).encode()
                else:
                    words = answer.split(" ")
                    for idx, word in enumerate(words):
                        tok = word if idx == 0 else f" {word}"
                        yield SSEEvent(event="token", data={"token": tok}).encode()
                        await asyncio.sleep(0)

                yield SSEEvent(
                    event="citations",
                    data={"citations": [cit.model_dump() for cit in citations]},
                ).encode()

                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                metrics = c.telemetry.build_metrics(
                    request_id=request_id,
                    route=accumulated.get("route", "rag"),
                    cache_hit="none",
                    step_count=accumulated.get("step_count", 0),
                    retry_count=accumulated.get("retry_count", 0),
                    abstained=abstained,
                    prompt_tokens=accumulated.get("prompt_tokens", 0),
                    completion_tokens=accumulated.get("completion_tokens", 0),
                    embedding_tokens=accumulated.get("embedding_tokens", 0) + cache_emb_tokens,
                    cache_ms=cache_ms,
                    retrieval_ms=accumulated.get("retrieval_ms", 0.0),
                    rerank_ms=accumulated.get("rerank_ms", 0.0),
                    mcp_ms=accumulated.get("mcp_ms", 0.0),
                    verification_ms=accumulated.get("verification_ms", 0.0),
                    llm_ms=accumulated.get("llm_ms", 0.0),
                    total_ms=total_ms,
                )
                await c.session_repo.append_turn(
                    payload.session_id,
                    user_query=payload.query,
                    assistant_answer=answer,
                    route=accumulated.get("route", "rag"),
                )
                if payload.use_cache and not chat_history:
                    await c.cache.store(
                        query=payload.query,
                        metadata_filters=payload.metadata_filters,
                        top_k=payload.top_k,
                        response=ChatResponse(
                            request_id=request_id,
                            session_id=payload.session_id,
                            route=accumulated.get("route", "rag"),
                            answer=answer,
                            abstained=abstained,
                            citations=citations,
                            tool_calls=accumulated.get("tool_calls", []),
                            state_verifications=accumulated.get("state_verifications", []),
                            steps=accumulated.get("steps", []),
                            telemetry=metrics,
                        ),
                    )

                yield SSEEvent(event="telemetry", data=metrics.model_dump(mode="json")).encode()
                yield SSEEvent(
                    event="done",
                    data={"request_id": request_id, "abstained": abstained},
                ).encode()
            except Exception as exc:
                yield SSEEvent(event="error", data={"message": str(exc)}).encode()

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    return router


"""Repositories for Hybrid RAG documents/chunks and Operational SQL state.

Provides two interchangeable implementations for every repository:
1. PostgresDocumentRepository / PostgresOpsRepository (production PostgreSQL + pgvector)
2. InMemoryDocumentRepository / InMemoryOpsRepository (fast deterministic CI / local development mode)

All Postgres queries strictly use parameterized SQL placeholders (%s) to prevent SQL injection.
"""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any, Protocol

import numpy as np
from pgvector import Vector

from copilot.db.pool import DatabaseManager
from copilot.schemas.ingestion import DocumentChunk


def _matches_metadata(chunk_meta: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    """Subset match mirroring PostgreSQL JSONB containment (`metadata @> filters`)."""
    if not filters:
        return True
    for key, expected in filters.items():
        if key not in chunk_meta:
            return False
        actual = chunk_meta[key]
        if isinstance(expected, dict) and isinstance(actual, dict):
            if not _matches_metadata(actual, expected):
                return False
        elif actual != expected:
            return False
    return True


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


# -----------------------------------------------------------------------------
# Document & Vector Repositories
# -----------------------------------------------------------------------------
class DocumentRepository(Protocol):
    async def upsert_document_and_chunks(
        self,
        *,
        source: str,
        metadata: dict[str, Any],
        page_count: int,
        chunks: list[DocumentChunk],
    ) -> int: ...

    async def search_vector(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 12,
        metadata_filters: dict[str, Any] | None = None,
        ef_search: int = 40,
    ) -> list[DocumentChunk]: ...

    async def get_chunks(
        self, metadata_filters: dict[str, Any] | None = None
    ) -> list[DocumentChunk]: ...

    async def list_documents(self) -> list[dict[str, Any]]: ...


class InMemoryDocumentRepository:
    """In-memory vector & metadata store matching PostgresDocumentRepository semantics."""

    def __init__(self) -> None:
        self._documents: dict[str, dict[str, Any]] = {}
        self._chunks: dict[str, DocumentChunk] = {}

    async def upsert_document_and_chunks(
        self,
        *,
        source: str,
        metadata: dict[str, Any],
        page_count: int,
        chunks: list[DocumentChunk],
    ) -> int:
        # Remove previous chunks for idempotent re-ingestion of the same source
        stale_ids = [cid for cid, c in self._chunks.items() if c.source == source]
        for cid in stale_ids:
            del self._chunks[cid]

        self._documents[source] = {
            "source": source,
            "doc_type": metadata.get("doc_type", "runbook"),
            "department": metadata.get("department", "platform"),
            "service": metadata.get("service", "general"),
            "version": metadata.get("version", "1.0"),
            "page_count": page_count,
            "chunk_count": len(chunks),
            "metadata": deepcopy(metadata),
            "updated_at": datetime.now(UTC).isoformat(),
        }
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk.model_copy(deep=True)
        return len(chunks)

    async def search_vector(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 12,
        metadata_filters: dict[str, Any] | None = None,
        ef_search: int = 40,
    ) -> list[DocumentChunk]:
        _ = ef_search  # HNSW tuning parameter applies to pgvector backend
        scored: list[tuple[float, DocumentChunk]] = []
        for chunk in self._chunks.values():
            if not _matches_metadata(chunk.metadata, metadata_filters):
                continue
            if not chunk.embedding:
                continue
            sim = _cosine_similarity(query_embedding, chunk.embedding)
            scored.append((sim, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[DocumentChunk] = []
        for rank, (sim, chunk) in enumerate(scored[:top_k], start=1):
            copied = chunk.model_copy(deep=True)
            copied.vector_score = round(sim, 6)
            copied.vector_rank = rank
            results.append(copied)
        return results

    async def get_chunks(
        self, metadata_filters: dict[str, Any] | None = None
    ) -> list[DocumentChunk]:
        return [
            chunk.model_copy(deep=True)
            for chunk in self._chunks.values()
            if _matches_metadata(chunk.metadata, metadata_filters)
        ]

    async def list_documents(self) -> list[dict[str, Any]]:
        return sorted(self._documents.values(), key=lambda d: d["source"])


class PostgresDocumentRepository:
    """PostgreSQL + pgvector repository using HNSW cosine search and JSONB pre-filtering."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    async def upsert_document_and_chunks(
        self,
        *,
        source: str,
        metadata: dict[str, Any],
        page_count: int,
        chunks: list[DocumentChunk],
    ) -> int:
        meta_json = json.dumps(metadata)
        async with self.db.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO documents (source, doc_type, department, service, version, page_count, metadata, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, NOW())
                ON CONFLICT (source) DO UPDATE SET
                    doc_type = EXCLUDED.doc_type,
                    department = EXCLUDED.department,
                    service = EXCLUDED.service,
                    version = EXCLUDED.version,
                    page_count = EXCLUDED.page_count,
                    metadata = EXCLUDED.metadata,
                    updated_at = NOW()
                RETURNING id
                """,
                (
                    source,
                    metadata.get("doc_type", "runbook"),
                    metadata.get("department", "platform"),
                    metadata.get("service", "general"),
                    metadata.get("version", "1.0"),
                    page_count,
                    meta_json,
                ),
            )
            doc_row = await cur.fetchone()
            document_id = doc_row["id"]

            await cur.execute("DELETE FROM doc_chunks WHERE source = %s", (source,))

            for chunk in chunks:
                if chunk.embedding is None:
                    raise ValueError(f"Chunk {chunk.chunk_id} is missing an embedding vector")
                await cur.execute(
                    """
                    INSERT INTO doc_chunks (
                        chunk_id, document_id, source, page, section,
                        chunk_index, content, metadata, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                    """,
                    (
                        chunk.chunk_id,
                        document_id,
                        chunk.source,
                        chunk.page,
                        chunk.section,
                        chunk.chunk_index,
                        chunk.content,
                        json.dumps(chunk.metadata),
                        Vector(chunk.embedding),
                    ),
                )
        return len(chunks)

    async def search_vector(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 12,
        metadata_filters: dict[str, Any] | None = None,
        ef_search: int = 40,
    ) -> list[DocumentChunk]:
        filters_json = json.dumps(metadata_filters or {})
        query_vec = Vector(query_embedding)
        async with self.db.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
            await cur.execute(
                """
                SELECT
                    chunk_id,
                    source,
                    page,
                    section,
                    chunk_index,
                    content,
                    metadata,
                    1 - (embedding <=> %s) AS vector_score
                FROM doc_chunks
                WHERE (%s::jsonb = '{}'::jsonb OR metadata @> %s::jsonb)
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (query_vec, filters_json, filters_json, query_vec, top_k),
            )
            rows = await cur.fetchall()

        results: list[DocumentChunk] = []
        for rank, row in enumerate(rows, start=1):
            results.append(
                DocumentChunk(
                    chunk_id=row["chunk_id"],
                    source=row["source"],
                    page=row["page"],
                    section=row["section"],
                    chunk_index=row["chunk_index"],
                    content=row["content"],
                    metadata=row["metadata"] or {},
                    vector_score=round(float(row["vector_score"]), 6),
                    vector_rank=rank,
                )
            )
        return results

    async def get_chunks(
        self, metadata_filters: dict[str, Any] | None = None
    ) -> list[DocumentChunk]:
        filters_json = json.dumps(metadata_filters or {})
        async with self.db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT chunk_id, source, page, section, chunk_index, content, metadata
                FROM doc_chunks
                WHERE (%s::jsonb = '{}'::jsonb OR metadata @> %s::jsonb)
                ORDER BY source, page, chunk_index
                """,
                (filters_json, filters_json),
            )
            rows = await cur.fetchall()
        return [
            DocumentChunk(
                chunk_id=row["chunk_id"],
                source=row["source"],
                page=row["page"],
                section=row["section"],
                chunk_index=row["chunk_index"],
                content=row["content"],
                metadata=row["metadata"] or {},
            )
            for row in rows
        ]

    async def list_documents(self) -> list[dict[str, Any]]:
        async with self.db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    d.source, d.doc_type, d.department, d.service, d.version,
                    d.page_count, d.metadata, d.updated_at,
                    COUNT(c.chunk_id) AS chunk_count
                FROM documents d
                LEFT JOIN doc_chunks c ON c.document_id = d.id
                GROUP BY d.id
                ORDER BY d.source
                """
            )
            rows = await cur.fetchall()
        return [
            {
                **row,
                "updated_at": row["updated_at"].isoformat() if row["updated_at"] else None,
            }
            for row in rows
        ]


# -----------------------------------------------------------------------------
# Operational SQL Repositories (used by Streamable HTTP MCP Tools & Verifier)
# -----------------------------------------------------------------------------
class OpsRepository(Protocol):
    async def list_incidents(
        self,
        *,
        status: str | None = None,
        severity: str | None = None,
        service_name: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]: ...

    async def get_incident(self, incident_id: int) -> dict[str, Any] | None: ...

    async def get_service_health(self, service_name: str) -> dict[str, Any] | None: ...

    async def get_deployment_history(
        self, service_name: str, *, limit: int = 10
    ) -> list[dict[str, Any]]: ...

    async def create_incident(
        self,
        *,
        title: str,
        service_name: str,
        severity: str,
        description: str,
        owner: str = "copilot-agent",
    ) -> dict[str, Any]: ...

    async def update_incident_status(
        self,
        *,
        incident_id: int,
        new_status: str,
        resolution_note: str = "",
        actor: str = "copilot-agent",
    ) -> dict[str, Any]: ...

    async def acknowledge_alert(
        self,
        *,
        incident_id: int,
        owner: str,
        actor: str = "copilot-agent",
    ) -> dict[str, Any]: ...

    async def list_audit_log(
        self,
        *,
        entity_type: str | None = None,
        entity_id: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]: ...


class InMemoryOpsRepository:
    """Seeded in-memory operational database mirroring PostgreSQL ops tables."""

    def __init__(self) -> None:
        now = datetime.now(UTC).isoformat()
        self.services: dict[str, dict[str, Any]] = {
            "payments-api": {
                "service_name": "payments-api",
                "owner_team": "checkout-sre",
                "tier": "tier-0",
                "status": "degraded",
                "error_budget_pct": 94.20,
                "active_version": "v2.14.3",
                "updated_at": now,
            },
            "auth-gateway": {
                "service_name": "auth-gateway",
                "owner_team": "identity-platform",
                "tier": "tier-0",
                "status": "healthy",
                "error_budget_pct": 99.95,
                "active_version": "v4.8.0",
                "updated_at": now,
            },
            "search-indexer": {
                "service_name": "search-indexer",
                "owner_team": "data-infra",
                "tier": "tier-1",
                "status": "healthy",
                "error_budget_pct": 99.40,
                "active_version": "v1.22.1",
                "updated_at": now,
            },
            "vector-worker": {
                "service_name": "vector-worker",
                "owner_team": "ai-platform",
                "tier": "tier-1",
                "status": "degraded",
                "error_budget_pct": 96.50,
                "active_version": "v3.2.0",
                "updated_at": now,
            },
        }
        self.incidents: dict[int, dict[str, Any]] = {
            101: {
                "incident_id": 101,
                "title": "payments-api high p99 checkout latency and pgpool saturation",
                "service_name": "payments-api",
                "severity": "P1",
                "status": "open",
                "owner": "oncall-sre",
                "description": "Checkout API p99 exceeded 1800ms after v2.14.3 rollout due to pool exhaustion.",
                "resolution_note": "",
                "created_at": now,
                "updated_at": now,
            },
            102: {
                "incident_id": 102,
                "title": "vector-worker OOMKill spikes during bulk PDF ingestion",
                "service_name": "vector-worker",
                "severity": "P2",
                "status": "acknowledged",
                "owner": "ai-oncall",
                "description": "Worker pods restarted 4 times while embedding 500-page manuals.",
                "resolution_note": "",
                "created_at": now,
                "updated_at": now,
            },
            103: {
                "incident_id": 103,
                "title": "auth-gateway TLS certificate rotation check",
                "service_name": "auth-gateway",
                "severity": "P3",
                "status": "resolved",
                "owner": "identity-oncall",
                "description": "Automated cert rotation completed with minor warning.",
                "resolution_note": "Verified TLS 1.3 handshake across all ingress nodes.",
                "created_at": now,
                "updated_at": now,
            },
        }
        self.deployments: list[dict[str, Any]] = [
            {
                "deployment_id": 201,
                "service_name": "payments-api",
                "version": "v2.14.3",
                "environment": "production",
                "status": "succeeded",
                "deployed_by": "release-bot",
                "deployed_at": now,
            },
            {
                "deployment_id": 202,
                "service_name": "payments-api",
                "version": "v2.14.2",
                "environment": "production",
                "status": "succeeded",
                "deployed_by": "release-bot",
                "deployed_at": now,
            },
            {
                "deployment_id": 203,
                "service_name": "vector-worker",
                "version": "v3.2.0",
                "environment": "production",
                "status": "succeeded",
                "deployed_by": "mlops-ci",
                "deployed_at": now,
            },
            {
                "deployment_id": 204,
                "service_name": "auth-gateway",
                "version": "v4.8.0",
                "environment": "production",
                "status": "succeeded",
                "deployed_by": "sec-ci",
                "deployed_at": now,
            },
        ]
        self.audit_log: list[dict[str, Any]] = []
        self._next_incident_id = 104
        self._next_audit_id = 1

    async def list_incidents(
        self,
        *,
        status: str | None = None,
        severity: str | None = None,
        service_name: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        rows = list(self.incidents.values())
        if status:
            rows = [r for r in rows if r["status"] == status]
        if severity:
            rows = [r for r in rows if r["severity"] == severity]
        if service_name:
            rows = [r for r in rows if r["service_name"] == service_name]
        rows.sort(key=lambda r: r["incident_id"], reverse=True)
        return deepcopy(rows[:limit])

    async def get_incident(self, incident_id: int) -> dict[str, Any] | None:
        inc = self.incidents.get(incident_id)
        return deepcopy(inc) if inc else None

    async def get_service_health(self, service_name: str) -> dict[str, Any] | None:
        svc = self.services.get(service_name)
        return deepcopy(svc) if svc else None

    async def get_deployment_history(
        self, service_name: str, *, limit: int = 10
    ) -> list[dict[str, Any]]:
        rows = [d for d in self.deployments if d["service_name"] == service_name]
        rows.sort(key=lambda d: d["deployment_id"], reverse=True)
        return deepcopy(rows[:limit])

    async def create_incident(
        self,
        *,
        title: str,
        service_name: str,
        severity: str,
        description: str,
        owner: str = "copilot-agent",
    ) -> dict[str, Any]:
        if service_name not in self.services:
            raise ValueError(f"Unknown service_name '{service_name}'")
        now = datetime.now(UTC).isoformat()
        inc_id = self._next_incident_id
        self._next_incident_id += 1
        record = {
            "incident_id": inc_id,
            "title": title,
            "service_name": service_name,
            "severity": severity,
            "status": "open",
            "owner": owner,
            "description": description,
            "resolution_note": "",
            "created_at": now,
            "updated_at": now,
        }
        self.incidents[inc_id] = record
        self._append_audit(
            tool_name="create_incident",
            entity_type="incident",
            entity_id=str(inc_id),
            previous_state={},
            new_state=record,
            actor=owner,
        )
        return deepcopy(record)

    async def update_incident_status(
        self,
        *,
        incident_id: int,
        new_status: str,
        resolution_note: str = "",
        actor: str = "copilot-agent",
    ) -> dict[str, Any]:
        inc = self.incidents.get(incident_id)
        if not inc:
            raise ValueError(f"Incident {incident_id} not found")
        prev = deepcopy(inc)
        inc["status"] = new_status
        if resolution_note:
            inc["resolution_note"] = resolution_note
        inc["updated_at"] = datetime.now(UTC).isoformat()
        self._append_audit(
            tool_name="update_incident_status",
            entity_type="incident",
            entity_id=str(incident_id),
            previous_state=prev,
            new_state=inc,
            actor=actor,
        )
        return deepcopy(inc)

    async def acknowledge_alert(
        self,
        *,
        incident_id: int,
        owner: str,
        actor: str = "copilot-agent",
    ) -> dict[str, Any]:
        inc = self.incidents.get(incident_id)
        if not inc:
            raise ValueError(f"Incident {incident_id} not found")
        prev = deepcopy(inc)
        inc["status"] = "acknowledged"
        inc["owner"] = owner
        inc["updated_at"] = datetime.now(UTC).isoformat()
        self._append_audit(
            tool_name="acknowledge_alert",
            entity_type="incident",
            entity_id=str(incident_id),
            previous_state=prev,
            new_state=inc,
            actor=actor,
        )
        return deepcopy(inc)

    async def list_audit_log(
        self,
        *,
        entity_type: str | None = None,
        entity_id: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        rows = self.audit_log
        if entity_type:
            rows = [r for r in rows if r["entity_type"] == entity_type]
        if entity_id:
            rows = [r for r in rows if r["entity_id"] == entity_id]
        return deepcopy(list(reversed(rows))[:limit])

    def _append_audit(
        self,
        *,
        tool_name: str,
        entity_type: str,
        entity_id: str,
        previous_state: dict[str, Any],
        new_state: dict[str, Any],
        actor: str,
    ) -> None:
        self.audit_log.append(
            {
                "audit_id": self._next_audit_id,
                "tool_name": tool_name,
                "entity_type": entity_type,
                "entity_id": entity_id,
                "previous_state": deepcopy(previous_state),
                "new_state": deepcopy(new_state),
                "actor": actor,
                "created_at": datetime.now(UTC).isoformat(),
            }
        )
        self._next_audit_id += 1


class PostgresOpsRepository:
    """Parameterized PostgreSQL operational repository with transactional audit logging."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    @staticmethod
    def _serialize(row: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, datetime):
                out[k] = v.isoformat()
            elif hasattr(v, "__float__") and type(v).__name__ == "Decimal":
                out[k] = float(v)
            else:
                out[k] = v
        return out

    async def list_incidents(
        self,
        *,
        status: str | None = None,
        severity: str | None = None,
        service_name: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        async with self.db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT incident_id, title, service_name, severity, status, owner,
                       description, resolution_note, created_at, updated_at
                FROM incidents
                WHERE (%s::text IS NULL OR status = %s)
                  AND (%s::text IS NULL OR severity = %s)
                  AND (%s::text IS NULL OR service_name = %s)
                ORDER BY incident_id DESC
                LIMIT %s
                """,
                (status, status, severity, severity, service_name, service_name, limit),
            )
            rows = await cur.fetchall()
        return [self._serialize(r) for r in rows]

    async def get_incident(self, incident_id: int) -> dict[str, Any] | None:
        async with self.db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT incident_id, title, service_name, severity, status, owner,
                       description, resolution_note, created_at, updated_at
                FROM incidents
                WHERE incident_id = %s
                """,
                (incident_id,),
            )
            row = await cur.fetchone()
        return self._serialize(row) if row else None

    async def get_service_health(self, service_name: str) -> dict[str, Any] | None:
        async with self.db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT service_name, owner_team, tier, status, error_budget_pct,
                       active_version, updated_at
                FROM services
                WHERE service_name = %s
                """,
                (service_name,),
            )
            row = await cur.fetchone()
        return self._serialize(row) if row else None

    async def get_deployment_history(
        self, service_name: str, *, limit: int = 10
    ) -> list[dict[str, Any]]:
        async with self.db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT deployment_id, service_name, version, environment,
                       status, deployed_by, deployed_at
                FROM deployments
                WHERE service_name = %s
                ORDER BY deployment_id DESC
                LIMIT %s
                """,
                (service_name, limit),
            )
            rows = await cur.fetchall()
        return [self._serialize(r) for r in rows]

    async def create_incident(
        self,
        *,
        title: str,
        service_name: str,
        severity: str,
        description: str,
        owner: str = "copilot-agent",
    ) -> dict[str, Any]:
        async with self.db.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                "SELECT service_name FROM services WHERE service_name = %s",
                (service_name,),
            )
            if not await cur.fetchone():
                raise ValueError(f"Unknown service_name '{service_name}'")
            await cur.execute(
                """
                INSERT INTO incidents (title, service_name, severity, status, owner, description)
                VALUES (%s, %s, %s, 'open', %s, %s)
                RETURNING incident_id, title, service_name, severity, status, owner,
                          description, resolution_note, created_at, updated_at
                """,
                (title, service_name, severity, owner, description),
            )
            created = self._serialize(await cur.fetchone())
            await cur.execute(
                """
                INSERT INTO ops_audit_log (tool_name, entity_type, entity_id, previous_state, new_state, actor)
                VALUES ('create_incident', 'incident', %s, '{}'::jsonb, %s::jsonb, %s)
                """,
                (str(created["incident_id"]), json.dumps(created), owner),
            )
        return created

    async def update_incident_status(
        self,
        *,
        incident_id: int,
        new_status: str,
        resolution_note: str = "",
        actor: str = "copilot-agent",
    ) -> dict[str, Any]:
        async with self.db.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                """
                SELECT incident_id, title, service_name, severity, status, owner,
                       description, resolution_note, created_at, updated_at
                FROM incidents WHERE incident_id = %s FOR UPDATE
                """,
                (incident_id,),
            )
            prev_row = await cur.fetchone()
            if not prev_row:
                raise ValueError(f"Incident {incident_id} not found")
            prev = self._serialize(prev_row)
            await cur.execute(
                """
                UPDATE incidents
                SET status = %s,
                    resolution_note = CASE WHEN %s <> '' THEN %s ELSE resolution_note END,
                    updated_at = NOW()
                WHERE incident_id = %s
                RETURNING incident_id, title, service_name, severity, status, owner,
                          description, resolution_note, created_at, updated_at
                """,
                (new_status, resolution_note, resolution_note, incident_id),
            )
            updated = self._serialize(await cur.fetchone())
            await cur.execute(
                """
                INSERT INTO ops_audit_log (tool_name, entity_type, entity_id, previous_state, new_state, actor)
                VALUES ('update_incident_status', 'incident', %s, %s::jsonb, %s::jsonb, %s)
                """,
                (str(incident_id), json.dumps(prev), json.dumps(updated), actor),
            )
        return updated

    async def acknowledge_alert(
        self,
        *,
        incident_id: int,
        owner: str,
        actor: str = "copilot-agent",
    ) -> dict[str, Any]:
        async with self.db.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                """
                SELECT incident_id, title, service_name, severity, status, owner,
                       description, resolution_note, created_at, updated_at
                FROM incidents WHERE incident_id = %s FOR UPDATE
                """,
                (incident_id,),
            )
            prev_row = await cur.fetchone()
            if not prev_row:
                raise ValueError(f"Incident {incident_id} not found")
            prev = self._serialize(prev_row)
            await cur.execute(
                """
                UPDATE incidents
                SET status = 'acknowledged', owner = %s, updated_at = NOW()
                WHERE incident_id = %s
                RETURNING incident_id, title, service_name, severity, status, owner,
                          description, resolution_note, created_at, updated_at
                """,
                (owner, incident_id),
            )
            updated = self._serialize(await cur.fetchone())
            await cur.execute(
                """
                INSERT INTO ops_audit_log (tool_name, entity_type, entity_id, previous_state, new_state, actor)
                VALUES ('acknowledge_alert', 'incident', %s, %s::jsonb, %s::jsonb, %s)
                """,
                (str(incident_id), json.dumps(prev), json.dumps(updated), actor),
            )
        return updated

    async def list_audit_log(
        self,
        *,
        entity_type: str | None = None,
        entity_id: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        async with self.db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT audit_id, tool_name, entity_type, entity_id,
                       previous_state, new_state, actor, created_at
                FROM ops_audit_log
                WHERE (%s::text IS NULL OR entity_type = %s)
                  AND (%s::text IS NULL OR entity_id = %s)
                ORDER BY audit_id DESC
                LIMIT %s
                """,
                (entity_type, entity_type, entity_id, entity_id, limit),
            )
            rows = await cur.fetchall()
        return [self._serialize(r) for r in rows]


# -----------------------------------------------------------------------------
# Multi-Turn Chat Session Repositories
# -----------------------------------------------------------------------------
class SessionRepository(Protocol):
    async def get_history(self, session_id: str, *, limit: int = 8) -> list[dict[str, Any]]: ...

    async def append_turn(
        self,
        session_id: str,
        *,
        user_query: str,
        assistant_answer: str,
        route: str = "rag",
    ) -> None: ...

    async def clear_session(self, session_id: str) -> int: ...

    async def list_sessions(self, *, limit: int = 20) -> list[dict[str, Any]]: ...


class InMemorySessionRepository:
    """In-memory multi-turn conversation store keyed by session_id."""

    def __init__(self) -> None:
        self._sessions: dict[str, list[dict[str, Any]]] = {}

    async def get_history(self, session_id: str, *, limit: int = 8) -> list[dict[str, Any]]:
        msgs = self._sessions.get(session_id, [])
        return deepcopy(msgs[-limit:])

    async def append_turn(
        self,
        session_id: str,
        *,
        user_query: str,
        assistant_answer: str,
        route: str = "rag",
    ) -> None:
        now = datetime.now(UTC).isoformat()
        history = self._sessions.setdefault(session_id, [])
        history.append({"role": "user", "content": user_query, "route": route, "created_at": now})
        history.append(
            {"role": "assistant", "content": assistant_answer, "route": route, "created_at": now}
        )

    async def clear_session(self, session_id: str) -> int:
        removed = len(self._sessions.pop(session_id, []))
        return removed

    async def list_sessions(self, *, limit: int = 20) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        for sid, msgs in self._sessions.items():
            if not msgs:
                continue
            summaries.append(
                {
                    "session_id": sid,
                    "message_count": len(msgs),
                    "last_updated": msgs[-1]["created_at"],
                }
            )
        summaries.sort(key=lambda s: s["last_updated"], reverse=True)
        return summaries[:limit]


class PostgresSessionRepository:
    """PostgreSQL multi-turn conversation store backed by chat_messages."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    async def get_history(self, session_id: str, *, limit: int = 8) -> list[dict[str, Any]]:
        async with self.db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT role, content, route, created_at
                FROM (
                    SELECT message_id, role, content, route, created_at
                    FROM chat_messages
                    WHERE session_id = %s
                    ORDER BY message_id DESC
                    LIMIT %s
                ) sub
                ORDER BY message_id ASC
                """,
                (session_id, limit),
            )
            rows = await cur.fetchall()
        return [
            {
                "role": r["role"],
                "content": r["content"],
                "route": r["route"],
                "created_at": r["created_at"].isoformat() if r["created_at"] else None,
            }
            for r in rows
        ]

    async def append_turn(
        self,
        session_id: str,
        *,
        user_query: str,
        assistant_answer: str,
        route: str = "rag",
    ) -> None:
        async with self.db.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO chat_messages (session_id, role, content, route)
                VALUES (%s, 'user', %s, %s), (%s, 'assistant', %s, %s)
                """,
                (session_id, user_query, route, session_id, assistant_answer, route),
            )

    async def clear_session(self, session_id: str) -> int:
        async with self.db.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM chat_messages WHERE session_id = %s RETURNING message_id",
                (session_id,),
            )
            rows = await cur.fetchall()
        return len(rows)

    async def list_sessions(self, *, limit: int = 20) -> list[dict[str, Any]]:
        async with self.db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT session_id, COUNT(*) AS message_count, MAX(created_at) AS last_updated
                FROM chat_messages
                GROUP BY session_id
                ORDER BY MAX(created_at) DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = await cur.fetchall()
        return [
            {
                "session_id": r["session_id"],
                "message_count": int(r["message_count"]),
                "last_updated": r["last_updated"].isoformat() if r["last_updated"] else None,
            }
            for r in rows
        ]

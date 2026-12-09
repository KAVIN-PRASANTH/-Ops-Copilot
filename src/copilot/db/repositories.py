"""Repository implementations supporting both PostgreSQL + pgvector and in-memory mode."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any, Protocol

from pgvector import Vector

from copilot.db.pool import DatabaseManager
from copilot.schemas.ingestion import DocumentChunk


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _matches_metadata(chunk_meta: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    return all(chunk_meta.get(k) == v for k, v in filters.items())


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
        stale_ids = [cid for cid, c in self._chunks.items() if c.source == source]
        for cid in stale_ids:
            del self._chunks[cid]

        self._documents[source] = {
            "source": source,
            "doc_type": metadata.get("doc_type", "policy"),
            "department": metadata.get("department", "hr"),
            "category": metadata.get("category", "general"),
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
        _ = ef_search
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
                INSERT INTO documents (source, doc_type, department, category, version, page_count, metadata, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, NOW())
                ON CONFLICT (source) DO UPDATE SET
                    doc_type = EXCLUDED.doc_type,
                    department = EXCLUDED.department,
                    category = EXCLUDED.category,
                    version = EXCLUDED.version,
                    page_count = EXCLUDED.page_count,
                    metadata = EXCLUDED.metadata,
                    updated_at = NOW()
                RETURNING id
                """,
                (
                    source,
                    metadata.get("doc_type", "policy"),
                    metadata.get("department", "hr"),
                    metadata.get("category", "general"),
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
                    d.source, d.doc_type, d.department, d.category, d.version,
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
# Operational HR SQL Repositories (Employees + Leave Requests + Audit Log)
# -----------------------------------------------------------------------------
class OpsRepository(Protocol):
    async def list_employees(
        self,
        *,
        department: str | None = None,
        employment_type: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]: ...

    async def get_employee(
        self,
        *,
        employee_id: int | None = None,
        employee_name: str | None = None,
    ) -> dict[str, Any] | None: ...

    async def list_leave_requests(
        self,
        *,
        status: str | None = None,
        department: str | None = None,
        leave_type: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]: ...

    async def get_leave_request(self, request_id: int) -> dict[str, Any] | None: ...

    async def create_leave_request(
        self,
        *,
        employee_id: int,
        leave_type: str,
        days_requested: int,
        start_date: str,
        reason: str,
        actor: str = "copilot-agent",
    ) -> dict[str, Any]: ...

    async def update_leave_status(
        self,
        *,
        request_id: int,
        new_status: str,
        reviewed_by: str = "",
        reviewer_note: str = "",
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
    """Seeded in-memory operational database mirroring PostgreSQL HR & audit tables."""

    def __init__(self) -> None:
        now = datetime.now(UTC).isoformat()
        self.employees: dict[int, dict[str, Any]] = {
            1: {
                "employee_id": 1,
                "full_name": "Priya Sharma",
                "email": "priya.sharma@company.com",
                "department": "finance",
                "role": "Senior Financial Analyst",
                "manager_name": "Ananya Nair",
                "employment_type": "full_time",
                "annual_leave_balance": 14,
                "sick_leave_balance": 8,
                "created_at": now,
                "updated_at": now,
            },
            2: {
                "employee_id": 2,
                "full_name": "Rahul Verma",
                "email": "rahul.verma@company.com",
                "department": "engineering",
                "role": "Backend Engineer",
                "manager_name": "Vikram Rao",
                "employment_type": "full_time",
                "annual_leave_balance": 18,
                "sick_leave_balance": 6,
                "created_at": now,
                "updated_at": now,
            },
            3: {
                "employee_id": 3,
                "full_name": "Ananya Nair",
                "email": "ananya.nair@company.com",
                "department": "sales",
                "role": "Sales Operations Manager",
                "manager_name": "Meera Iyer",
                "employment_type": "full_time",
                "annual_leave_balance": 12,
                "sick_leave_balance": 10,
                "created_at": now,
                "updated_at": now,
            },
            4: {
                "employee_id": 4,
                "full_name": "Vikram Rao",
                "email": "vikram.rao@company.com",
                "department": "analytics",
                "role": "Data Intern",
                "manager_name": "Rahul Verma",
                "employment_type": "intern",
                "annual_leave_balance": 0,
                "sick_leave_balance": 5,
                "created_at": now,
                "updated_at": now,
            },
        }
        self.leave_requests: dict[int, dict[str, Any]] = {
            101: {
                "request_id": 101,
                "employee_id": 1,
                "employee_name": "Priya Sharma",
                "department": "finance",
                "leave_type": "annual",
                "days_requested": 3,
                "start_date": "2026-12-15",
                "reason": "Family wedding travel out of town.",
                "status": "pending",
                "reviewed_by": "",
                "reviewer_note": "",
                "created_at": now,
                "updated_at": now,
            },
            102: {
                "request_id": 102,
                "employee_id": 2,
                "employee_name": "Rahul Verma",
                "department": "engineering",
                "leave_type": "annual",
                "days_requested": 7,
                "start_date": "2026-12-22",
                "reason": "Year-end overseas holiday trip.",
                "status": "pending",
                "reviewed_by": "",
                "reviewer_note": "",
                "created_at": now,
                "updated_at": now,
            },
            103: {
                "request_id": 103,
                "employee_id": 3,
                "employee_name": "Ananya Nair",
                "department": "sales",
                "leave_type": "sick",
                "days_requested": 4,
                "start_date": "2026-12-10",
                "reason": "High fever and doctor advised rest.",
                "status": "pending",
                "reviewed_by": "",
                "reviewer_note": "",
                "created_at": now,
                "updated_at": now,
            },
            104: {
                "request_id": 104,
                "employee_id": 4,
                "employee_name": "Vikram Rao",
                "department": "analytics",
                "leave_type": "wfh",
                "days_requested": 2,
                "start_date": "2026-12-08",
                "reason": "University exam preparation days from home.",
                "status": "approved",
                "reviewed_by": "rahul-verma",
                "reviewer_note": "Approved 2 WFH days per intern policy.",
                "created_at": now,
                "updated_at": now,
            },
        }
        self.audit_log: list[dict[str, Any]] = []
        self._next_request_id = 105
        self._next_audit_id = 1

    async def list_employees(
        self,
        *,
        department: str | None = None,
        employment_type: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        rows = list(self.employees.values())
        if department:
            rows = [r for r in rows if r["department"].lower() == department.lower()]
        if employment_type:
            rows = [r for r in rows if r["employment_type"] == employment_type]
        rows.sort(key=lambda r: r["employee_id"])
        return deepcopy(rows[:limit])

    async def get_employee(
        self,
        *,
        employee_id: int | None = None,
        employee_name: str | None = None,
    ) -> dict[str, Any] | None:
        if employee_id is not None:
            emp = self.employees.get(employee_id)
            return deepcopy(emp) if emp else None
        if employee_name:
            needle = employee_name.strip().lower()
            for emp in self.employees.values():
                if needle in emp["full_name"].lower():
                    return deepcopy(emp)
        return None

    async def list_leave_requests(
        self,
        *,
        status: str | None = None,
        department: str | None = None,
        leave_type: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        rows = list(self.leave_requests.values())
        if status:
            rows = [r for r in rows if r["status"] == status]
        if department:
            rows = [r for r in rows if r["department"].lower() == department.lower()]
        if leave_type:
            rows = [r for r in rows if r["leave_type"] == leave_type]
        rows.sort(key=lambda r: r["request_id"], reverse=True)
        return deepcopy(rows[:limit])

    async def get_leave_request(self, request_id: int) -> dict[str, Any] | None:
        req = self.leave_requests.get(request_id)
        return deepcopy(req) if req else None

    async def create_leave_request(
        self,
        *,
        employee_id: int,
        leave_type: str,
        days_requested: int,
        start_date: str,
        reason: str,
        actor: str = "copilot-agent",
    ) -> dict[str, Any]:
        emp = self.employees.get(employee_id)
        if not emp:
            raise ValueError(f"Employee #{employee_id} not found")
        now = datetime.now(UTC).isoformat()
        req_id = self._next_request_id
        self._next_request_id += 1
        record = {
            "request_id": req_id,
            "employee_id": employee_id,
            "employee_name": emp["full_name"],
            "department": emp["department"],
            "leave_type": leave_type,
            "days_requested": days_requested,
            "start_date": start_date,
            "reason": reason,
            "status": "pending",
            "reviewed_by": "",
            "reviewer_note": "",
            "created_at": now,
            "updated_at": now,
        }
        self.leave_requests[req_id] = record
        self._append_audit(
            tool_name="create_leave_request",
            entity_type="leave_request",
            entity_id=str(req_id),
            previous_state={},
            new_state=record,
            actor=actor,
        )
        return deepcopy(record)

    async def update_leave_status(
        self,
        *,
        request_id: int,
        new_status: str,
        reviewed_by: str = "",
        reviewer_note: str = "",
        actor: str = "copilot-agent",
    ) -> dict[str, Any]:
        req = self.leave_requests.get(request_id)
        if not req:
            raise ValueError(f"Leave request #{request_id} not found")
        prev = deepcopy(req)
        old_status = req["status"]
        req["status"] = new_status
        if reviewed_by:
            req["reviewed_by"] = reviewed_by
        if reviewer_note:
            req["reviewer_note"] = reviewer_note
        req["updated_at"] = datetime.now(UTC).isoformat()

        if new_status == "approved" and old_status != "approved":
            emp = self.employees.get(req["employee_id"])
            if emp:
                if req["leave_type"] == "annual":
                    emp["annual_leave_balance"] = max(
                        0, emp["annual_leave_balance"] - req["days_requested"]
                    )
                elif req["leave_type"] == "sick":
                    emp["sick_leave_balance"] = max(
                        0, emp["sick_leave_balance"] - req["days_requested"]
                    )
                emp["updated_at"] = req["updated_at"]

        self._append_audit(
            tool_name="update_leave_status",
            entity_type="leave_request",
            entity_id=str(request_id),
            previous_state=prev,
            new_state=req,
            actor=reviewed_by or actor,
        )
        return deepcopy(req)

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
    """Parameterized PostgreSQL operational repository for HR employees, leaves & audit logs."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    @staticmethod
    def _serialize(row: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in row.items():
            out[k] = v.isoformat() if isinstance(v, datetime) else v
        return out

    async def list_employees(
        self,
        *,
        department: str | None = None,
        employment_type: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        async with self.db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT employee_id, full_name, email, department, role, manager_name,
                       employment_type, annual_leave_balance, sick_leave_balance, created_at, updated_at
                FROM employees
                WHERE (%s::text IS NULL OR LOWER(department) = LOWER(%s))
                  AND (%s::text IS NULL OR employment_type = %s)
                ORDER BY employee_id ASC
                LIMIT %s
                """,
                (department, department, employment_type, employment_type, limit),
            )
            rows = await cur.fetchall()
        return [self._serialize(r) for r in rows]

    async def get_employee(
        self,
        *,
        employee_id: int | None = None,
        employee_name: str | None = None,
    ) -> dict[str, Any] | None:
        async with self.db.connection() as conn, conn.cursor() as cur:
            if employee_id is not None:
                await cur.execute(
                    """
                    SELECT employee_id, full_name, email, department, role, manager_name,
                           employment_type, annual_leave_balance, sick_leave_balance, created_at, updated_at
                    FROM employees
                    WHERE employee_id = %s
                    """,
                    (employee_id,),
                )
            elif employee_name:
                await cur.execute(
                    """
                    SELECT employee_id, full_name, email, department, role, manager_name,
                           employment_type, annual_leave_balance, sick_leave_balance, created_at, updated_at
                    FROM employees
                    WHERE full_name ILIKE %s
                    ORDER BY employee_id ASC
                    LIMIT 1
                    """,
                    (f"%{employee_name.strip()}%",),
                )
            else:
                return None
            row = await cur.fetchone()
        return self._serialize(row) if row else None

    async def list_leave_requests(
        self,
        *,
        status: str | None = None,
        department: str | None = None,
        leave_type: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        async with self.db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT request_id, employee_id, employee_name, department, leave_type,
                       days_requested, start_date, reason, status, reviewed_by, reviewer_note,
                       created_at, updated_at
                FROM leave_requests
                WHERE (%s::text IS NULL OR status = %s)
                  AND (%s::text IS NULL OR LOWER(department) = LOWER(%s))
                  AND (%s::text IS NULL OR leave_type = %s)
                ORDER BY request_id DESC
                LIMIT %s
                """,
                (status, status, department, department, leave_type, leave_type, limit),
            )
            rows = await cur.fetchall()
        return [self._serialize(r) for r in rows]

    async def get_leave_request(self, request_id: int) -> dict[str, Any] | None:
        async with self.db.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT request_id, employee_id, employee_name, department, leave_type,
                       days_requested, start_date, reason, status, reviewed_by, reviewer_note,
                       created_at, updated_at
                FROM leave_requests
                WHERE request_id = %s
                """,
                (request_id,),
            )
            row = await cur.fetchone()
        return self._serialize(row) if row else None

    async def create_leave_request(
        self,
        *,
        employee_id: int,
        leave_type: str,
        days_requested: int,
        start_date: str,
        reason: str,
        actor: str = "copilot-agent",
    ) -> dict[str, Any]:
        async with self.db.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                "SELECT employee_id, full_name, department FROM employees WHERE employee_id = %s",
                (employee_id,),
            )
            emp = await cur.fetchone()
            if not emp:
                raise ValueError(f"Employee #{employee_id} not found")
            await cur.execute(
                """
                INSERT INTO leave_requests (
                    employee_id, employee_name, department, leave_type,
                    days_requested, start_date, reason, status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'pending')
                RETURNING request_id, employee_id, employee_name, department, leave_type,
                          days_requested, start_date, reason, status, reviewed_by, reviewer_note,
                          created_at, updated_at
                """,
                (
                    employee_id,
                    emp["full_name"],
                    emp["department"],
                    leave_type,
                    days_requested,
                    start_date,
                    reason,
                ),
            )
            created = self._serialize(await cur.fetchone())
            await cur.execute(
                """
                INSERT INTO ops_audit_log (tool_name, entity_type, entity_id, previous_state, new_state, actor)
                VALUES ('create_leave_request', 'leave_request', %s, '{}'::jsonb, %s::jsonb, %s)
                """,
                (str(created["request_id"]), json.dumps(created), actor),
            )
        return created

    async def update_leave_status(
        self,
        *,
        request_id: int,
        new_status: str,
        reviewed_by: str = "",
        reviewer_note: str = "",
        actor: str = "copilot-agent",
    ) -> dict[str, Any]:
        async with self.db.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                """
                SELECT request_id, employee_id, employee_name, department, leave_type,
                       days_requested, start_date, reason, status, reviewed_by, reviewer_note,
                       created_at, updated_at
                FROM leave_requests WHERE request_id = %s FOR UPDATE
                """,
                (request_id,),
            )
            prev_row = await cur.fetchone()
            if not prev_row:
                raise ValueError(f"Leave request #{request_id} not found")
            prev = self._serialize(prev_row)

            await cur.execute(
                """
                UPDATE leave_requests
                SET status = %s,
                    reviewed_by = CASE WHEN %s <> '' THEN %s ELSE reviewed_by END,
                    reviewer_note = CASE WHEN %s <> '' THEN %s ELSE reviewer_note END,
                    updated_at = NOW()
                WHERE request_id = %s
                RETURNING request_id, employee_id, employee_name, department, leave_type,
                          days_requested, start_date, reason, status, reviewed_by, reviewer_note,
                          created_at, updated_at
                """,
                (new_status, reviewed_by, reviewed_by, reviewer_note, reviewer_note, request_id),
            )
            updated = self._serialize(await cur.fetchone())

            if new_status == "approved" and prev["status"] != "approved":
                if prev["leave_type"] == "annual":
                    await cur.execute(
                        """
                        UPDATE employees
                        SET annual_leave_balance = GREATEST(annual_leave_balance - %s, 0),
                            updated_at = NOW()
                        WHERE employee_id = %s
                        """,
                        (prev["days_requested"], prev["employee_id"]),
                    )
                elif prev["leave_type"] == "sick":
                    await cur.execute(
                        """
                        UPDATE employees
                        SET sick_leave_balance = GREATEST(sick_leave_balance - %s, 0),
                            updated_at = NOW()
                        WHERE employee_id = %s
                        """,
                        (prev["days_requested"], prev["employee_id"]),
                    )

            await cur.execute(
                """
                INSERT INTO ops_audit_log (tool_name, entity_type, entity_id, previous_state, new_state, actor)
                VALUES ('update_leave_status', 'leave_request', %s, %s::jsonb, %s::jsonb, %s)
                """,
                (str(request_id), json.dumps(prev), json.dumps(updated), reviewed_by or actor),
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
        return len(self._sessions.pop(session_id, []))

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

"""Database layer: PostgreSQL + pgvector pool, migrations, and dual-backend repositories."""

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

__all__ = [
    "DatabaseManager",
    "DocumentRepository",
    "InMemoryDocumentRepository",
    "InMemoryOpsRepository",
    "InMemorySessionRepository",
    "OpsRepository",
    "PostgresDocumentRepository",
    "PostgresOpsRepository",
    "PostgresSessionRepository",
    "SessionRepository",
    "bootstrap_postgres_schema",
]


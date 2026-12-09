"""Idempotent schema bootstrapper for PostgreSQL + pgvector."""

from pathlib import Path

from copilot.db.pool import DatabaseManager


async def bootstrap_postgres_schema(
    db: DatabaseManager,
    *,
    init_sql_path: Path | None = None,
    embedding_dimension: int = 1536,
) -> None:
    """Execute db/init.sql idempotently and align pgvector dimension with active model."""
    sql_path = init_sql_path or Path(__file__).resolve().parents[3] / "db" / "init.sql"
    sql_text = sql_path.read_text(encoding="utf-8")
    if embedding_dimension != 1536:
        sql_text = sql_text.replace("vector(1536)", f"vector({embedding_dimension})")

    async with db.connection() as conn:
        await conn.execute(sql_text)
        # Reconcile vector dimension if docker-entrypoint-initdb.d pre-created empty table at 1536
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT format_type(a.atttypid, a.atttypmod) AS vec_type,
                       (SELECT COUNT(*) FROM doc_chunks) AS chunk_count
                FROM pg_attribute a
                JOIN pg_class c ON a.attrelid = c.oid
                WHERE c.relname = 'doc_chunks' AND a.attname = 'embedding'
                """
            )
            row = await cur.fetchone()
            expected_type = f"vector({embedding_dimension})"
            if row and row["vec_type"] != expected_type and int(row["chunk_count"]) == 0:
                await cur.execute("DROP INDEX IF EXISTS idx_doc_chunks_embedding_hnsw")
                await cur.execute(
                    f"ALTER TABLE doc_chunks ALTER COLUMN embedding TYPE {expected_type}"
                )
                await cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_doc_chunks_embedding_hnsw
                        ON doc_chunks
                        USING hnsw (embedding vector_cosine_ops)
                        WITH (m = 16, ef_construction = 64)
                    """
                )
        await conn.commit()

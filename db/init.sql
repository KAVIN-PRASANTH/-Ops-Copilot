-- =============================================================================
-- Enterprise Knowledge & Ops Copilot — PostgreSQL + pgvector Schema
-- Supports:
--   1. Hybrid RAG storage (documents + doc_chunks with HNSW vector index + GIN metadata)
--   2. HR & Ops SQL tables (employees, leave_requests, ops_audit_log) for MCP tools
--   3. Multi-turn session memory (chat_messages)
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- -----------------------------------------------------------------------------
-- 1. Knowledge Base Tables (Hybrid RAG)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    source TEXT NOT NULL UNIQUE,
    doc_type TEXT NOT NULL DEFAULT 'policy',
    department TEXT NOT NULL DEFAULT 'hr',
    category TEXT NOT NULL DEFAULT 'general',
    version TEXT NOT NULL DEFAULT '1.0',
    page_count INTEGER NOT NULL DEFAULT 1,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS doc_chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    source TEXT NOT NULL,
    page INTEGER NOT NULL CHECK (page >= 1),
    section TEXT NOT NULL DEFAULT 'Overview',
    chunk_index INTEGER NOT NULL DEFAULT 0,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(1536) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- HNSW index for fast approximate cosine similarity search
CREATE INDEX IF NOT EXISTS idx_doc_chunks_embedding_hnsw
    ON doc_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- GIN index for JSONB metadata pre-filtering (WHERE metadata @> $1::jsonb)
CREATE INDEX IF NOT EXISTS idx_doc_chunks_metadata_gin
    ON doc_chunks
    USING gin (metadata);

CREATE INDEX IF NOT EXISTS idx_doc_chunks_source_page
    ON doc_chunks (source, page);

-- -----------------------------------------------------------------------------
-- 2. Operational HR SQL Tables (Streamable HTTP MCP Server Tools)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS employees (
    employee_id SERIAL PRIMARY KEY,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    department TEXT NOT NULL,
    role TEXT NOT NULL,
    manager_name TEXT NOT NULL,
    employment_type TEXT NOT NULL CHECK (employment_type IN ('full_time', 'intern', 'contractor')),
    annual_leave_balance INTEGER NOT NULL DEFAULT 20 CHECK (annual_leave_balance >= 0),
    sick_leave_balance INTEGER NOT NULL DEFAULT 10 CHECK (sick_leave_balance >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS leave_requests (
    request_id SERIAL PRIMARY KEY,
    employee_id INTEGER NOT NULL REFERENCES employees(employee_id) ON DELETE CASCADE,
    employee_name TEXT NOT NULL,
    department TEXT NOT NULL,
    leave_type TEXT NOT NULL CHECK (leave_type IN ('annual', 'sick', 'wfh', 'parental')),
    days_requested INTEGER NOT NULL CHECK (days_requested >= 1 AND days_requested <= 90),
    start_date TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'rejected', 'cancelled')),
    reviewed_by TEXT NOT NULL DEFAULT '',
    reviewer_note TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS ops_audit_log (
    audit_id SERIAL PRIMARY KEY,
    tool_name TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    previous_state JSONB NOT NULL DEFAULT '{}'::jsonb,
    new_state JSONB NOT NULL DEFAULT '{}'::jsonb,
    actor TEXT NOT NULL DEFAULT 'copilot-agent',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- -----------------------------------------------------------------------------
-- 3. Multi-Turn Session Memory
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS chat_messages (
    message_id SERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    route TEXT NOT NULL DEFAULT 'rag',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session_id
    ON chat_messages (session_id, message_id DESC);

-- -----------------------------------------------------------------------------
-- 4. Idempotent Starter Employee & Leave Seed Data
-- -----------------------------------------------------------------------------
INSERT INTO employees (
    employee_id, full_name, email, department, role, manager_name,
    employment_type, annual_leave_balance, sick_leave_balance
)
VALUES
    (1, 'Priya Sharma', 'priya.sharma@company.com', 'finance', 'Senior Financial Analyst', 'Ananya Nair', 'full_time', 14, 8),
    (2, 'Rahul Verma', 'rahul.verma@company.com', 'engineering', 'Backend Engineer', 'Vikram Rao', 'full_time', 18, 6),
    (3, 'Ananya Nair', 'ananya.nair@company.com', 'sales', 'Sales Operations Manager', 'Meera Iyer', 'full_time', 12, 10),
    (4, 'Vikram Rao', 'vikram.rao@company.com', 'analytics', 'Data Intern', 'Rahul Verma', 'intern', 0, 5)
ON CONFLICT (employee_id) DO NOTHING;

SELECT setval('employees_employee_id_seq', COALESCE((SELECT MAX(employee_id) FROM employees), 4));

INSERT INTO leave_requests (
    request_id, employee_id, employee_name, department, leave_type,
    days_requested, start_date, reason, status, reviewed_by, reviewer_note
)
VALUES
    (101, 1, 'Priya Sharma', 'finance', 'annual', 3, '2026-12-15', 'Family wedding travel out of town.', 'pending', '', ''),
    (102, 2, 'Rahul Verma', 'engineering', 'annual', 7, '2026-12-22', 'Year-end overseas holiday trip.', 'pending', '', ''),
    (103, 3, 'Ananya Nair', 'sales', 'sick', 4, '2026-12-10', 'High fever and doctor advised rest.', 'pending', '', ''),
    (104, 4, 'Vikram Rao', 'analytics', 'wfh', 2, '2026-12-08', 'University exam preparation days from home.', 'approved', 'rahul-verma', 'Approved 2 WFH days per intern policy.')
ON CONFLICT (request_id) DO NOTHING;

SELECT setval('leave_requests_request_id_seq', COALESCE((SELECT MAX(request_id) FROM leave_requests), 104));

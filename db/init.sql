-- =============================================================================
-- Enterprise Knowledge & Ops Copilot — PostgreSQL + pgvector Schema
-- Supports:
--   1. Hybrid RAG storage (documents + doc_chunks with HNSW vector index + GIN metadata)
--   2. Operational SQL tables (services, incidents, deployments, ops_audit_log)
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- -----------------------------------------------------------------------------
-- 1. Knowledge Base Tables (Hybrid RAG)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    source TEXT NOT NULL UNIQUE,
    doc_type TEXT NOT NULL DEFAULT 'runbook',
    department TEXT NOT NULL DEFAULT 'platform',
    service TEXT NOT NULL DEFAULT 'general',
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
-- 2. Operational SQL Tables (Streamable HTTP MCP Server Tools)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS services (
    service_name TEXT PRIMARY KEY,
    owner_team TEXT NOT NULL,
    tier TEXT NOT NULL CHECK (tier IN ('tier-0', 'tier-1', 'tier-2')),
    status TEXT NOT NULL CHECK (status IN ('healthy', 'degraded', 'outage')),
    error_budget_pct NUMERIC(5,2) NOT NULL DEFAULT 99.90,
    active_version TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS incidents (
    incident_id SERIAL PRIMARY KEY,
    title TEXT NOT NULL,
    service_name TEXT NOT NULL REFERENCES services(service_name),
    severity TEXT NOT NULL CHECK (severity IN ('P0', 'P1', 'P2', 'P3')),
    status TEXT NOT NULL CHECK (status IN ('open', 'acknowledged', 'mitigating', 'resolved')),
    owner TEXT NOT NULL DEFAULT 'unassigned',
    description TEXT NOT NULL DEFAULT '',
    resolution_note TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS deployments (
    deployment_id SERIAL PRIMARY KEY,
    service_name TEXT NOT NULL REFERENCES services(service_name),
    version TEXT NOT NULL,
    environment TEXT NOT NULL CHECK (environment IN ('staging', 'canary', 'production')),
    status TEXT NOT NULL CHECK (status IN ('succeeded', 'failed', 'rolled_back', 'in_progress')),
    deployed_by TEXT NOT NULL,
    deployed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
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
-- 3. Idempotent Initial Operational Seed Data
-- -----------------------------------------------------------------------------
INSERT INTO services (service_name, owner_team, tier, status, error_budget_pct, active_version)
VALUES
    ('payments-api', 'checkout-sre', 'tier-0', 'degraded', 94.20, 'v2.14.3'),
    ('auth-gateway', 'identity-platform', 'tier-0', 'healthy', 99.95, 'v4.8.0'),
    ('search-indexer', 'data-infra', 'tier-1', 'healthy', 99.40, 'v1.22.1'),
    ('vector-worker', 'ai-platform', 'tier-1', 'degraded', 96.50, 'v3.2.0')
ON CONFLICT (service_name) DO NOTHING;

INSERT INTO incidents (incident_id, title, service_name, severity, status, owner, description, resolution_note)
VALUES
    (101, 'payments-api high p99 checkout latency and pgpool saturation', 'payments-api', 'P1', 'open', 'oncall-sre', 'Checkout API p99 exceeded 1800ms after v2.14.3 rollout due to pool exhaustion.', ''),
    (102, 'vector-worker OOMKill spikes during bulk PDF ingestion', 'vector-worker', 'P2', 'acknowledged', 'ai-oncall', 'Worker pods restarted 4 times while embedding 500-page manuals.', ''),
    (103, 'auth-gateway TLS certificate rotation check', 'auth-gateway', 'P3', 'resolved', 'identity-oncall', 'Automated cert rotation completed with minor warning.', 'Verified TLS 1.3 handshake across all ingress nodes.')
ON CONFLICT (incident_id) DO NOTHING;

SELECT setval('incidents_incident_id_seq', COALESCE((SELECT MAX(incident_id) FROM incidents), 103));

INSERT INTO deployments (deployment_id, service_name, version, environment, status, deployed_by)
VALUES
    (201, 'payments-api', 'v2.14.3', 'production', 'succeeded', 'release-bot'),
    (202, 'payments-api', 'v2.14.2', 'production', 'succeeded', 'release-bot'),
    (203, 'vector-worker', 'v3.2.0', 'production', 'succeeded', 'mlops-ci'),
    (204, 'auth-gateway', 'v4.8.0', 'production', 'succeeded', 'sec-ci')
ON CONFLICT (deployment_id) DO NOTHING;

SELECT setval('deployments_deployment_id_seq', COALESCE((SELECT MAX(deployment_id) FROM deployments), 204));


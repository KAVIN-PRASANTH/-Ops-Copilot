# Enterprise Knowledge & Ops Copilot (Hybrid RAG + LangGraph + MCP)

A production-structured AI & Python engineering platform combining:

- **Hybrid Vector RAG Engine**: PDF & Markdown ingestion into **PostgreSQL + pgvector** (`HNSW` index) + **BM25** lexical retrieval merged via **Reciprocal Rank Fusion (RRF)**, **Cross-Encoder reranking**, and **JSONB metadata pre-filtering**.
- **Stateful LangGraph + Streamable HTTP MCP Agent**: Dynamic routing (`rag`, `mcp_ops`, `hybrid`) calling a custom **Model Context Protocol (MCP)** server (`POST /mcp`) executing parameterized read/write SQL tools with bounded retry and `max_steps` guardrails.
- **Grounded Citations & State Verification**: Strict `[source:page]` inline citations, low-confidence abstention (`"insufficient evidence in docs"`), and post-action SQL state-verification assertions confirming mutating tool calls reached expected database transitions.
- **Production Streaming, Caching & CI/CD Evals**: FastAPI Server-Sent Events (**SSE**) step/token streaming, **Redis** exact + semantic caching, per-query latency/token/cost telemetry, automated regression evals (`pytest` + LLM-as-a-Judge Recall@K, faithfulness, tool-call accuracy), **Docker Compose**, and **GitHub Actions CI/CD**.

---

## Project Structure

```text
enterprise-ops-copilot/
├── data/docs/                      # Drop your PDF/Markdown docs here for local ingestion
├── db/init.sql                     # PostgreSQL + pgvector (HNSW + GIN) & operational SQL schema
├── evals/
│   ├── dataset.json                # Golden eval cases (RAG, abstention, MCP read/write, hybrid)
│   └── runner.py                   # Recall@K, MRR, Faithfulness Judge, Tool-Call Accuracy harness
├── scripts/
│   ├── generate_sample_pdf.py      # Builds 4-page HR PDF (hr-benefits-and-onboarding.pdf)
│   ├── run_evals.py                # CLI regression eval runner
│   └── seed_db.py                  # Standalone Postgres schema init + document ingestion script
├── src/copilot/
│   ├── config.py                   # Pydantic v2 settings & token cost estimator
│   ├── schemas/                    # Typed Pydantic models for Chat, SSE, Ingestion, MCP, Evals
│   ├── db/                         # Async psycopg3 + pgvector pool, migrations & repositories
│   ├── providers/                  # OpenAIProvider, DeterministicMockProvider, CrossEncoderReranker
│   ├── ingestion/                  # PDF/Markdown loaders, section chunker, batch pipeline
│   ├── retrieval/                  # PgVectorRetriever, BM25Retriever, RRF, HybridRetriever
│   ├── mcp_server/                 # Streamable HTTP MCP server (POST /mcp), SQL tools, MCP client
│   ├── agent/                      # Stateful LangGraph StateGraph, SQL state verifier, citation guardrail
│   ├── cache/                      # Redis exact + semantic vector similarity cache
│   ├── telemetry/                  # Per-query latency/token/cost metrics & rolling summary
│   ├── static/index.html           # Interactive SSE demo console UI
│   └── api/                        # FastAPI app, lifespan DI container, REST + SSE endpoints
├── tests/
│   ├── fixtures/docs/              # Sample runbooks, SOPs & multi-page PDF used by tests/evals
│   └── ...                         # Unit, integration, and automated regression eval tests
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/ci.yml
```

---

## Quickstart (Two Modes)

### Mode 1: Local Development & Test Mode (Zero External Credentials Required)
Default `.env.example` settings run with `LLM_PROVIDER=mock`, `DATABASE_BACKEND=memory`, and graceful local cache fallback so you can run the UI, test SSE streaming, and execute all evals locally without external credentials:

```powershell
# 1. Activate venv (already created at .venv) or create one
.\.venv\Scripts\Activate.ps1

# 2. Run linter & all unit/integration/eval tests
ruff check src tests evals scripts
pytest -v
python scripts/run_evals.py

# 3. Start FastAPI server & open Demo UI at http://localhost:8000
uvicorn copilot.api.app:app --reload --port 8000
```

### Mode 2: Free Open / NVIDIA Models + Cloud or Docker Database

#### Option A — NVIDIA NIM Free API (`build.nvidia.com`)
Create a free API key at `build.nvidia.com` and configure `.env`:
```env
LLM_PROVIDER=nvidia
NVIDIA_API_KEY=nvapi-...
# Auto-defaults to:
#   OPENAI_BASE_URL=https://integrate.api.nvidia.com/v1
#   OPENAI_CHAT_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
#   OPENAI_EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-1b
#   EMBEDDING_DIMENSION=1024
```

#### Option B — 100% Local Open Models via Ollama (Zero API Key)
```powershell
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```
```env
LLM_PROVIDER=ollama
# Auto-defaults to http://localhost:11434/v1, llama3.1:8b, nomic-embed-text (768-dim)
```

#### Database & Cache Options (No Cloudflare D1 needed — keep real PostgreSQL + pgvector)
1. **Local Docker Compose** (free, runs `pgvector/pgvector:pg16` + `redis:7-alpine`):
   ```powershell
   docker compose up --build
   ```
2. **Free Cloud Managed PostgreSQL + pgvector + Redis** (if you don't want local Docker):
   - **Neon** (`neon.tech`) or **Supabase** (`supabase.com`) for managed PostgreSQL with `pgvector` pre-installed (`DATABASE_BACKEND=postgres`, `DATABASE_URL=postgresql://...?sslmode=require`).
   - **Upstash** (`upstash.com`) for free managed Redis (`REDIS_URL=rediss://...`).
   - Start the server via `python -m copilot` (handles Windows `SelectorEventLoop` automatically for `psycopg3` async) or `uvicorn copilot.api.app:app --reload --port 8000` (auto-initializes `db/init.sql` with matching vector dimension and ingests any files in `data/docs/`). Copy files from `tests/fixtures/docs/` into `data/docs/` if you want sample engineering docs loaded.

---

## Key API & MCP Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Interactive SSE Demo UI (live LangGraph trace, citations, SQL ops table) |
| `/health` | `GET` | DB, Redis, indexed documents, and MCP tool availability |
| `/api/v1/ingest` | `POST` | Chunk, embed, and upsert PDFs/Markdown into pgvector |
| `/api/v1/chat` | `POST` | Synchronous grounded response + citations + telemetry |
| `/api/v1/chat/stream` | `POST` | Server-Sent Events (`step`, `retrieval`, `tool_call`, `verification`, `token`, `citations`, `telemetry`, `done`) |
| `/api/v1/telemetry` | `GET` | Aggregate latency (`p95_latency_ms`), `cache_hit_rate`, token & USD cost summary |
| `/api/v1/ops/employees` | `GET` | Inspect live employee directory & leave balances in SQL (`department`, `employment_type` filters) |
| `/api/v1/ops/leaves` | `GET` | Inspect live employee leave requests in SQL (`status`, `department`, `leave_type` filters) |
| `/api/v1/ops/leaves/{request_id}` | `GET` | Fetch single leave request + its SQL audit history |
| `/mcp` | `POST` | Custom Streamable HTTP MCP server (`initialize`, `tools/list`, `tools/call` over JSON or SSE) |

### Example `curl` Commands

```bash
# Stream Hybrid RAG + SSE steps & tokens
curl -N -X POST http://localhost:8001/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query":"When is a doctor medical certificate required for sick leave?","metadata_filters":{"category":"leave"}}'

# Call custom Streamable HTTP MCP server directly
curl -X POST http://localhost:8001/mcp \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{"jsonrpc":"2.0","id":"1","method":"tools/list","params":{}}'
```


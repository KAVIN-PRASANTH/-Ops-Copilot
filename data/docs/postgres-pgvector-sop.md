---
doc_type: sop
department: data-infra
service: vector-worker
version: "1.8"
---

<!-- page: 1 -->
# PostgreSQL pgvector HNSW & Ingestion SOP

## 1. HNSW Index Tuning (`m` and `ef_construction`)
Our production `doc_chunks` table uses `vector_cosine_ops` with an HNSW index configured at `m = 16` and `ef_construction = 64`.

- Set session-level `SET LOCAL hnsw.ef_search = 40` for standard low-latency Hybrid RAG queries (<15ms index scan).
- Increase `hnsw.ef_search` to `80` when high Recall@K is prioritized over tail latency during batch evaluation runs.
- Always apply JSONB metadata pre-filtering (`metadata @> '{"service": "..."}'`) supported by the GIN index to keep candidate sets compact.

<!-- page: 2 -->
## 2. Vector Worker Memory & Bulk PDF Ingestion Guardrails
When `vector-worker` experiences **OOMKill** spikes during bulk PDF ingestion:

1. Cap PDF batch embedding size to **32 chunks per OpenAI embedding request** (`EMBEDDING_BATCH_SIZE=32`).
2. Enforce chunk size between **600 and 800 characters** with **120-character overlap** so memory stays predictable under 1.5 GiB per worker pod.
3. Enable Redis semantic cache (`SEMANTIC_CACHE_THRESHOLD=0.95`) to offload repeated architectural queries from vector scans.
4. Quarantine malformed PDFs larger than **200 pages** to the async dead-letter queue instead of retrying synchronously.


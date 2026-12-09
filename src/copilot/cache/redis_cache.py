"""Redis exact-match and semantic vector similarity cache for RAG responses.

Design rules:
1. Exact cache uses SHA-256 of (normalized query + metadata_filters + top_k).
2. Semantic cache stores query embeddings in Redis and checks cosine similarity >= threshold.
3. Queries with operational/mutating SQL intent bypass cache reads and writes so DB state
   is never served stale.
4. Redis failures degrade gracefully (circuit-open bypass) without failing user requests.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Literal

import redis.asyncio as aioredis

from copilot.config import Settings
from copilot.providers.llm import LLMProvider, cosine_similarity
from copilot.schemas.chat import ChatResponse

_OPS_BYPASS_KEYWORDS = (
    "list employee",
    "all employee",
    "employee #",
    "priya sharma",
    "rahul verma",
    "ananya nair",
    "vikram rao",
    "leave request",
    "leave requests",
    "pending leave",
    "approved leave",
    "approve ",
    "reject ",
    "cancel ",
    "leave balance",
    "remaining leave",
    "create ",
    "update ",
)


@dataclass(slots=True)
class CacheLookupResult:
    hit_type: Literal["none", "exact", "semantic"] = "none"
    similarity: float | None = None
    response: ChatResponse | None = None
    embedding_tokens: int = 0
    latency_ms: float = 0.0


class SemanticCache:
    """Two-tier Redis cache (exact key + semantic cosine similarity) with in-memory fallback."""

    SEMANTIC_HASH_KEY = "copilot:semantic:entries"
    MAX_SEMANTIC_ENTRIES = 200

    def __init__(
        self,
        *,
        settings: Settings,
        llm: LLMProvider,
        redis_client: aioredis.Redis | None = None,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self._redis = redis_client
        # In-memory mirror used when REDIS_ENABLED=false or Redis is unavailable in local tests
        self._local_exact: dict[str, str] = {}
        self._local_semantic: dict[str, dict[str, Any]] = {}

    @staticmethod
    def should_bypass_cache(query: str) -> bool:
        """Operational read/write queries must never hit stale cached answers."""
        lower = query.lower()
        return any(kw in lower for kw in _OPS_BYPASS_KEYWORDS)

    @staticmethod
    def build_exact_key(
        query: str,
        metadata_filters: dict[str, Any] | None,
        top_k: int | None,
    ) -> str:
        canonical = json.dumps(
            {
                "q": " ".join(query.strip().lower().split()),
                "filters": metadata_filters or {},
                "top_k": top_k or 0,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return f"copilot:exact:{digest}"

    async def ping(self) -> bool:
        if not self.settings.redis_enabled or self._redis is None:
            return False
        try:
            return bool(await self._redis.ping())
        except Exception:
            return False

    async def lookup(
        self,
        *,
        query: str,
        metadata_filters: dict[str, Any] | None = None,
        top_k: int | None = None,
    ) -> CacheLookupResult:
        t0 = time.perf_counter()
        if self.should_bypass_cache(query):
            return CacheLookupResult(latency_ms=round((time.perf_counter() - t0) * 1000.0, 2))

        exact_key = self.build_exact_key(query, metadata_filters, top_k)

        # 1. Exact lookup (Redis -> local fallback)
        raw_exact = await self._get_exact(exact_key)
        if raw_exact:
            cached = ChatResponse.model_validate_json(raw_exact)
            return CacheLookupResult(
                hit_type="exact",
                similarity=1.0,
                response=cached,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 2. Semantic lookup (embedding cosine similarity >= threshold)
        entries = await self._get_semantic_entries()
        if not entries:
            return CacheLookupResult(latency_ms=round((time.perf_counter() - t0) * 1000.0, 2))

        vectors, emb_tokens = await self.llm.embed_texts([query])
        q_vec = vectors[0]
        target_filters = metadata_filters or {}

        best_sim = -1.0
        best_payload: str | None = None
        for entry in entries.values():
            if (entry.get("filters") or {}) != target_filters:
                continue
            sim = cosine_similarity(q_vec, entry["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_payload = entry["response_json"]

        if best_payload and best_sim >= self.settings.semantic_cache_threshold:
            cached = ChatResponse.model_validate_json(best_payload)
            return CacheLookupResult(
                hit_type="semantic",
                similarity=round(best_sim, 4),
                response=cached,
                embedding_tokens=emb_tokens,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        return CacheLookupResult(
            embedding_tokens=emb_tokens,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    async def store(
        self,
        *,
        query: str,
        metadata_filters: dict[str, Any] | None,
        top_k: int | None,
        response: ChatResponse,
    ) -> None:
        """Persist non-mutating, non-abstained RAG responses in exact + semantic cache."""
        if response.route != "rag" or response.abstained or response.tool_calls:
            return

        exact_key = self.build_exact_key(query, metadata_filters, top_k)
        payload_json = response.model_dump_json()

        await self._set_exact(exact_key, payload_json)

        vectors, _ = await self.llm.embed_texts([query])
        sem_entry = {
            "query": query,
            "filters": metadata_filters or {},
            "embedding": vectors[0],
            "response_json": payload_json,
        }
        await self._set_semantic_entry(exact_key, sem_entry)

    async def clear(self) -> None:
        self._local_exact.clear()
        self._local_semantic.clear()
        if self.settings.redis_enabled and self._redis is not None:
            try:
                keys = await self._redis.keys("copilot:*")
                if keys:
                    await self._redis.delete(*keys)
            except Exception:
                pass

    # --- Storage helpers with circuit-breaker degradation ---
    async def _get_exact(self, key: str) -> str | None:
        if self.settings.redis_enabled and self._redis is not None:
            try:
                val = await self._redis.get(key)
                if val is not None:
                    return val.decode("utf-8") if isinstance(val, bytes) else str(val)
            except Exception:
                pass
        return self._local_exact.get(key)

    async def _set_exact(self, key: str, value: str) -> None:
        self._local_exact[key] = value
        if self.settings.redis_enabled and self._redis is not None:
            with contextlib.suppress(Exception):
                await self._redis.set(key, value, ex=self.settings.cache_ttl_seconds)

    async def _get_semantic_entries(self) -> dict[str, dict[str, Any]]:
        if self.settings.redis_enabled and self._redis is not None:
            try:
                raw_map = await self._redis.hgetall(self.SEMANTIC_HASH_KEY)
                if raw_map:
                    parsed: dict[str, dict[str, Any]] = {}
                    for k, v in raw_map.items():
                        key_str = k.decode("utf-8") if isinstance(k, bytes) else str(k)
                        val_str = v.decode("utf-8") if isinstance(v, bytes) else str(v)
                        parsed[key_str] = json.loads(val_str)
                    return parsed
            except Exception:
                pass
        return self._local_semantic

    async def _set_semantic_entry(self, key: str, entry: dict[str, Any]) -> None:
        if len(self._local_semantic) >= self.MAX_SEMANTIC_ENTRIES:
            oldest = next(iter(self._local_semantic))
            del self._local_semantic[oldest]
        self._local_semantic[key] = entry

        if self.settings.redis_enabled and self._redis is not None:
            try:
                await self._redis.hset(self.SEMANTIC_HASH_KEY, key, json.dumps(entry))
                await self._redis.expire(self.SEMANTIC_HASH_KEY, self.settings.cache_ttl_seconds)
            except Exception:
                pass

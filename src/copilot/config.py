"""Centralized application configuration using Pydantic v2 Settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Approximate USD pricing per 1M tokens for telemetry cost estimation.
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
    "text-embedding-3-large": {"input": 0.13, "output": 0.0},
    # NVIDIA NIM free-tier / open-weight defaults (update rates if using paid NIM tier)
    "nvidia/nemotron-3.5-super-vl-120b-a12b": {"input": 0.0, "output": 0.0},
    "nvidia/nemotron-3.5-embed-1b": {"input": 0.0, "output": 0.0},
    "meta/llama-3.1-70b-instruct": {"input": 0.0, "output": 0.0},
    "meta/llama-3.3-70b-instruct": {"input": 0.0, "output": 0.0},
    # Local Ollama open models
    "llama3.1:8b": {"input": 0.0, "output": 0.0},
    "nomic-embed-text": {"input": 0.0, "output": 0.0},
    "deterministic-mock": {"input": 0.0, "output": 0.0},
}

PROVIDER_DEFAULT_URLS: dict[str, str] = {
    "nvidia": "https://integrate.api.nvidia.com/v1",
    "ollama": "http://localhost:11434/v1",
}


class Settings(BaseSettings):
    """Typed environment settings shared across API, RAG, LangGraph, MCP, and Evals."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "Enterprise Knowledge & Ops Copilot"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # LLM & Embeddings ("openai", "nvidia", "ollama", or "mock")
    llm_provider: Literal["openai", "nvidia", "ollama", "mock"] = "mock"
    openai_api_key: str = ""
    nvidia_api_key: str = ""
    openai_base_url: str = ""
    openai_chat_model: str = ""
    openai_embedding_model: str = ""
    embedding_dimension: int = Field(default=0, ge=0, le=4096)

    # Reranker
    reranker_backend: Literal["heuristic", "openai", "cross_encoder"] = "heuristic"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # PostgreSQL + pgvector
    database_backend: Literal["postgres", "memory"] = "memory"
    database_url: str = "postgresql://copilot:copilot@localhost:5432/copilot_db"
    pgvector_hnsw_m: int = Field(default=16, ge=4, le=64)
    pgvector_hnsw_ef_construction: int = Field(default=64, ge=16, le=512)
    pgvector_hnsw_ef_search: int = Field(default=40, ge=10, le=512)

    # Redis Cache
    redis_enabled: bool = True
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = Field(default=3600, ge=10)
    semantic_cache_threshold: float = Field(default=0.95, ge=0.5, le=1.0)

    # Hybrid RAG
    chunk_size: int = Field(default=700, ge=150, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    vector_top_k: int = Field(default=12, ge=1, le=100)
    bm25_top_k: int = Field(default=12, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1, le=200)
    rrf_top_n: int = Field(default=10, ge=1, le=50)
    rerank_top_k: int = Field(default=5, ge=1, le=20)
    abstention_score_threshold: float = Field(default=0.25, ge=0.0, le=1.0)

    # LangGraph & MCP Guardrails
    mcp_server_url: str = "http://localhost:8000/mcp"
    agent_max_steps: int = Field(default=12, ge=2, le=30)
    agent_max_retries: int = Field(default=2, ge=0, le=5)
    agent_max_replan_rounds: int = Field(default=3, ge=0, le=8)
    enable_sql_state_verification: bool = True

    # Evals
    eval_use_live_llm: bool = False
    eval_min_recall_at_k: float = 0.80
    eval_min_faithfulness: float = 0.85
    eval_min_tool_accuracy: float = 0.90

    @model_validator(mode="after")
    def _apply_provider_defaults(self) -> "Settings":
        if not self.openai_base_url and self.llm_provider in PROVIDER_DEFAULT_URLS:
            self.openai_base_url = PROVIDER_DEFAULT_URLS[self.llm_provider]

        if not self.openai_chat_model:
            self.openai_chat_model = {
                "nvidia": "nvidia/nemotron-3.5-super-vl-120b-a12b",
                "ollama": "llama3.1:8b",
                "openai": "gpt-4o-mini",
                "mock": "deterministic-mock",
            }[self.llm_provider]

        if not self.openai_embedding_model:
            self.openai_embedding_model = {
                "nvidia": "nvidia/nemotron-3.5-embed-1b",
                "ollama": "nomic-embed-text",
                "openai": "text-embedding-3-small",
                "mock": "deterministic-mock",
            }[self.llm_provider]

        if self.embedding_dimension == 0:
            self.embedding_dimension = {
                "nvidia": 1024,
                "ollama": 768,
                "openai": 1536,
                "mock": 1536,
            }[self.llm_provider]
        return self

    @property
    def is_live_llm(self) -> bool:
        """True when backed by OpenAI, NVIDIA NIM, or Ollama instead of offline mock."""
        return self.llm_provider != "mock"

    @property
    def effective_api_key(self) -> str:
        """Resolve API key across NVIDIA_API_KEY, OPENAI_API_KEY, or Ollama local placeholder."""
        if self.llm_provider == "nvidia":
            return self.nvidia_api_key or self.openai_api_key
        if self.llm_provider == "ollama":
            return self.openai_api_key or "ollama"
        return self.openai_api_key

    def estimate_cost_usd(
        self,
        *,
        chat_model: str | None = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        embedding_tokens: int = 0,
    ) -> float:
        """Compute estimated USD cost for a request from token counts."""
        model_key = chat_model or (
            self.openai_chat_model if self.is_live_llm else "deterministic-mock"
        )
        chat_rates = MODEL_PRICING_PER_1M.get(model_key, {"input": 0.0, "output": 0.0})
        emb_rates = MODEL_PRICING_PER_1M.get(
            self.openai_embedding_model if self.is_live_llm else "deterministic-mock",
            {"input": 0.0, "output": 0.0},
        )
        cost = (
            (prompt_tokens / 1_000_000) * chat_rates["input"]
            + (completion_tokens / 1_000_000) * chat_rates["output"]
            + (embedding_tokens / 1_000_000) * emb_rates["input"]
        )
        return round(cost, 8)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()

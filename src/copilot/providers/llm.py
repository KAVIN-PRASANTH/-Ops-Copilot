"""LLM and Embedding providers: OpenAI API (production) and DeterministicMockProvider (offline/CI)."""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from openai import AsyncOpenAI

from copilot.config import Settings
from copilot.schemas.chat import ABSTENTION_TEXT

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*")

# Light synonym normalization so offline mock embeddings align semantically
_SYNONYM_CANONICAL: dict[str, str] = {
    "fix": "remediate",
    "mitigate": "remediate",
    "resolve": "remediate",
    "troubleshoot": "remediate",
    "oom": "oomkill",
    "oomkilled": "oomkill",
    "memory": "memory",
    "ram": "memory",
    "pool": "pgpool",
    "exhaustion": "saturation",
    "saturated": "saturation",
    "latency": "latency",
    "slow": "latency",
    "p99": "latency",
    "rollback": "rollback",
    "revert": "rollback",
    "cache": "cache",
    "caching": "cache",
    "hnsw": "hnsw",
    "pgvector": "pgvector",
    "vector": "vector",
    "incident": "incident",
    "incidents": "incident",
    "alert": "incident",
    "deploy": "deployment",
    "deployments": "deployment",
    "rollout": "deployment",
    "replicas": "autoscaling",
    "hpa": "autoscaling",
    "autoscale": "autoscaling",
}


_EMBEDDING_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "should", "the", "to", "we",
    "what", "when", "where", "which", "who", "why", "with",
}


def _extract_features(text: str) -> list[tuple[str, float]]:
    """Extract normalized unigrams, bigrams, and canonical domain tokens."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    expanded: list[str] = []
    for tok in raw_tokens:
        if tok in _EMBEDDING_STOPWORDS:
            continue
        parts = [p for p in re.split(r"[\-_.]", tok) if p]
        expanded.append(_SYNONYM_CANONICAL.get(tok, tok))
        for p in parts:
            if p != tok and p not in _EMBEDDING_STOPWORDS:
                expanded.append(_SYNONYM_CANONICAL.get(p, p))

    if not expanded:
        expanded = raw_tokens

    features: list[tuple[str, float]] = [(f"u:{t}", 1.0) for t in expanded]
    for i in range(len(expanded) - 1):
        features.append((f"b:{expanded[i]}_{expanded[i+1]}", 1.3))
    return features


@dataclass(slots=True)
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    model: str


@dataclass(slots=True)
class StreamDelta:
    token: str = ""
    done: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMProvider(Protocol):
    model_name: str

    async def embed_texts(
        self, texts: list[str], *, input_type: Literal["query", "passage"] = "query"
    ) -> tuple[list[list[float]], int]: ...

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 700,
    ) -> LLMResponse: ...

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 700,
    ) -> AsyncIterator[StreamDelta]: ...


class DeterministicMockProvider:
    """Offline deterministic provider for local development, unit tests, and credential-free CI.

    - Embeddings use L2-normalized signed feature hashing over unigrams/bigrams/synonyms,
      giving meaningful cosine similarity for Hybrid RAG and Redis semantic caching.
    - Generation extracts grounded sentences from provided [source:page] evidence blocks
      and tool outputs, or returns the exact abstention string when no context exists.
    """

    def __init__(self, embedding_dimension: int = 1536) -> None:
        self.embedding_dimension = embedding_dimension
        self.model_name = "deterministic-mock"

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.embedding_dimension, dtype=np.float32)
        features = _extract_features(text)
        if not features:
            vec[0] = 1.0
            return vec.tolist()

        for feat, weight in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.embedding_dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    async def embed_texts(
        self, texts: list[str], *, input_type: Literal["query", "passage"] = "query"
    ) -> tuple[list[list[float]], int]:
        _ = input_type
        vectors = [self._embed_one(t) for t in texts]
        approx_tokens = sum(max(1, len(t.split())) for t in texts)
        return vectors, approx_tokens

    def _synthesize_from_prompt(self, messages: list[dict[str, str]]) -> str:
        user_msg = "\n".join(m["content"] for m in messages if m["role"] == "user")
        # Extract evidence chunks formatted by synthesis prompt
        evidence_matches = re.findall(
            r"\[([^\[\]:]+:\d+)\]\s*(.+?)(?=\n\[[^\[\]:]+:\d+\]|\n\nTOOLS:|\Z)",
            user_msg,
            flags=re.DOTALL,
        )
        tools_match = re.search(r"TOOLS:\s*(.+?)(?:\n\nQUESTION:|\Z)", user_msg, flags=re.DOTALL)
        question_match = re.search(r"QUESTION:\s*(.+)$", user_msg, flags=re.DOTALL)
        question = question_match.group(1).strip() if question_match else user_msg
        q_tokens = {
            _SYNONYM_CANONICAL.get(t, t)
            for t in _TOKEN_RE.findall(question.lower())
            if len(t) > 2
        }

        sections: list[str] = []

        if tools_match and tools_match.group(1).strip() not in ("", "None"):
            tool_summary = tools_match.group(1).strip()
            sections.append(f"**Operational State & Tool Results:**\n{tool_summary}")

        if evidence_matches:
            scored_lines: list[tuple[int, str, str]] = []
            for tag, body in evidence_matches:
                for raw_line in body.splitlines():
                    line = raw_line.strip(" -#")
                    if len(line) < 18:
                        continue
                    line_tokens = {
                        _SYNONYM_CANONICAL.get(t, t)
                        for t in _TOKEN_RE.findall(line.lower())
                    }
                    overlap = len(q_tokens & line_tokens)
                    scored_lines.append((overlap, tag, line))
            scored_lines.sort(key=lambda item: item[0], reverse=True)
            chosen = scored_lines[:4] if scored_lines else []
            if chosen:
                bullets = [f"- {line} [{tag}]" for _, tag, line in chosen]
                sections.append("**Documented Guidance:**\n" + "\n".join(bullets))
            else:
                tag, body = evidence_matches[0]
                snippet = " ".join(body.split())[:220]
                sections.append(f"**Documented Guidance:**\n- {snippet} [{tag}]")

        if not sections:
            return ABSTENTION_TEXT

        return "\n\n".join(sections)

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 700,
    ) -> LLMResponse:
        _ = (temperature, max_tokens)
        answer = self._synthesize_from_prompt(messages)
        prompt_tokens = sum(max(1, len(m["content"].split())) for m in messages)
        completion_tokens = max(1, len(answer.split()))
        return LLMResponse(
            text=answer,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=self.model_name,
        )

    async def stream_generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 700,
    ) -> AsyncIterator[StreamDelta]:
        resp = await self.generate(messages, temperature=temperature, max_tokens=max_tokens)
        words = resp.text.split(" ")
        for idx, word in enumerate(words):
            chunk = word if idx == 0 else f" {word}"
            yield StreamDelta(token=chunk, done=False)
            await asyncio.sleep(0)
        yield StreamDelta(
            token="",
            done=True,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
        )


class OpenAIProvider:
    """OpenAI-compatible provider supporting OpenAI, NVIDIA NIM, and local Ollama endpoints."""

    def __init__(self, settings: Settings) -> None:
        api_key = settings.effective_api_key
        if not api_key:
            key_var = "NVIDIA_API_KEY" if settings.llm_provider == "nvidia" else "OPENAI_API_KEY"
            raise ValueError(
                f"{key_var} is required when LLM_PROVIDER='{settings.llm_provider}'. "
                "Provide it in .env or switch LLM_PROVIDER='mock' for offline mode."
            )
        client_kwargs: dict[str, str] = {"api_key": api_key}
        if settings.openai_base_url:
            client_kwargs["base_url"] = settings.openai_base_url

        self.provider_name = settings.llm_provider
        self.client = AsyncOpenAI(**client_kwargs)  # type: ignore[arg-type]
        self.model_name = settings.openai_chat_model
        self.embedding_model = settings.openai_embedding_model
        self.embedding_dimension = settings.embedding_dimension

    async def embed_texts(
        self, texts: list[str], *, input_type: Literal["query", "passage"] = "query"
    ) -> tuple[list[list[float]], int]:
        if not texts:
            return [], 0
        kwargs: dict = {"model": self.embedding_model, "input": texts}
        if self.provider_name == "openai":
            kwargs["dimensions"] = self.embedding_dimension
        elif self.provider_name == "nvidia":
            # NVIDIA NIM asymmetric retrievers require input_type; Nemotron embed models support dimensions
            kwargs["extra_body"] = {"input_type": input_type, "truncate": "END"}
            if "nemotron" in self.embedding_model.lower():
                kwargs["dimensions"] = self.embedding_dimension

        response = await self.client.embeddings.create(**kwargs)
        vectors = [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
        tokens = response.usage.total_tokens if response.usage else 0
        return vectors, tokens

    def _chat_extra_kwargs(self, *, temperature: float = 0.0) -> dict:
        kwargs: dict = {}
        if self.provider_name == "nvidia":
            if temperature == 0.0:
                kwargs["seed"] = 42
            if "nemotron" in self.model_name.lower():
                kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        return kwargs

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 700,
    ) -> LLMResponse:
        response = await self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            **self._chat_extra_kwargs(temperature=temperature),
        )
        text = response.choices[0].message.content or ""
        usage = response.usage
        return LLMResponse(
            text=text.strip(),
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            model=self.model_name,
        )

    async def stream_generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 700,
    ) -> AsyncIterator[StreamDelta]:
        stream = await self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
            **self._chat_extra_kwargs(temperature=temperature),
        )
        prompt_tokens = 0
        completion_tokens = 0
        async for event in stream:
            if event.usage:
                prompt_tokens = event.usage.prompt_tokens
                completion_tokens = event.usage.completion_tokens
            if event.choices and event.choices[0].delta.content:
                yield StreamDelta(token=event.choices[0].delta.content, done=False)
        yield StreamDelta(
            token="",
            done=True,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Factory creating OpenAI-compatible provider (OpenAI/NVIDIA/Ollama) or Mock provider."""
    if settings.is_live_llm:
        return OpenAIProvider(settings)
    return DeterministicMockProvider(embedding_dimension=settings.embedding_dimension)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Shared cosine similarity helper used across cache and scoring."""
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    val = float(np.dot(va, vb) / denom)
    return max(-1.0, min(1.0, val if not math.isnan(val) else 0.0))

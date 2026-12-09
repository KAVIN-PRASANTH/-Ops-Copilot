"""Unit tests for OpenAI-compatible multi-provider settings (NVIDIA NIM, Ollama, OpenAI)."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from copilot.config import Settings
from copilot.providers.llm import OpenAIProvider, build_llm_provider


def test_nvidia_nim_provider_defaults() -> None:
    settings = Settings(_env_file=None, llm_provider="nvidia", nvidia_api_key="nvapi-test-key")
    assert settings.is_live_llm is True
    assert settings.openai_base_url == "https://integrate.api.nvidia.com/v1"
    assert settings.openai_chat_model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert settings.openai_embedding_model == "nvidia/nemotron-3.5-embed-1b"
    assert settings.embedding_dimension == 1024
    provider = build_llm_provider(settings)
    assert isinstance(provider, OpenAIProvider)
    assert provider.provider_name == "nvidia"


def test_ollama_open_model_defaults() -> None:
    settings = Settings(_env_file=None, llm_provider="ollama")
    assert settings.is_live_llm is True
    assert settings.openai_base_url == "http://localhost:11434/v1"
    assert settings.openai_chat_model == "llama3.1:8b"
    assert settings.openai_embedding_model == "nomic-embed-text"
    assert settings.embedding_dimension == 768
    assert settings.effective_api_key == "ollama"
    provider = build_llm_provider(settings)
    assert isinstance(provider, OpenAIProvider)


@pytest.mark.asyncio
async def test_nvidia_embeddings_pass_asymmetric_input_type() -> None:
    settings = Settings(_env_file=None, llm_provider="nvidia", nvidia_api_key="nvapi-test-key")
    provider = OpenAIProvider(settings)

    mock_item = MagicMock(index=0, embedding=[0.1] * 1024)
    mock_resp = MagicMock(data=[mock_item], usage=MagicMock(total_tokens=12))
    create_mock = AsyncMock(return_value=mock_resp)
    provider.client.embeddings.create = create_mock  # type: ignore[method-assign]

    vecs, tokens = await provider.embed_texts(["annual leave policy"], input_type="passage")
    assert len(vecs) == 1 and len(vecs[0]) == 1024
    assert tokens == 12
    call_kwargs = create_mock.call_args.kwargs
    assert call_kwargs["extra_body"] == {"input_type": "passage", "truncate": "END"}
    assert call_kwargs["dimensions"] == 1024


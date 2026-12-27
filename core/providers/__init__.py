"""Inference provider construction."""

from __future__ import annotations

from core.inference import InferenceProvider


def create_inference_provider() -> InferenceProvider:
    """Create Leo's configured provider; Ollama is the only supported provider."""
    from core.config import settings
    from core.providers.ollama import OllamaProvider
    from langchain_ollama import ChatOllama

    return OllamaProvider(
        model=settings.model,
        base_url=settings.ollama_url,
        keep_alive=settings.ollama_keep_alive,
        client_factory=ChatOllama,
    )


__all__ = ["create_inference_provider"]

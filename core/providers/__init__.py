"""Inference provider construction."""

from __future__ import annotations

from core.inference import InferenceProvider


class ProviderUnavailableError(RuntimeError):
    """Raised when the configured provider cannot be selected safely."""


def create_inference_provider() -> InferenceProvider:
    """Create the selected provider without switching to another provider."""
    from core.config import settings

    provider_name = getattr(settings, "inference_provider", "ollama")
    if provider_name == "ollama":
        from core.providers.ollama import OllamaProvider
        from langchain_ollama import ChatOllama

        return OllamaProvider(
            model=settings.model,
            base_url=settings.ollama_url,
            keep_alive=settings.ollama_keep_alive,
            client_factory=ChatOllama,
        )
    if provider_name != "groq":
        raise ProviderUnavailableError("The configured inference provider is invalid.")
    if not getattr(settings, "cloud_enabled", False):
        raise ProviderUnavailableError("Cloud inference is disabled.")
    raise ProviderUnavailableError(
        "Groq inference is not enabled until H3.3 consent and context isolation."
    )


__all__ = ["create_inference_provider"]

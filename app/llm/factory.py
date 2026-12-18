"""Provider factory selecting LLM and Embedding implementations from config."""

from __future__ import annotations

from collections.abc import Callable

from app.config import Settings, get_settings
from app.llm.base import EmbeddingProvider, LLMConfigurationError, LLMProvider
from app.llm.gemini import GeminiEmbeddingProvider, GeminiLLMProvider

LLMBuilder = Callable[[Settings], LLMProvider]
EmbeddingBuilder = Callable[[Settings], EmbeddingProvider]


def _build_gemini_llm(settings: Settings) -> LLMProvider:
    return GeminiLLMProvider(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        max_retries=settings.gemini_max_retries,
        retry_base_seconds=settings.gemini_retry_base_seconds,
        retry_max_seconds=settings.gemini_retry_max_seconds,
    )


def _build_gemini_embeddings(settings: Settings) -> EmbeddingProvider:
    return GeminiEmbeddingProvider(
        api_key=settings.gemini_api_key,
        model=settings.gemini_embedding_model,
        output_dimensionality=settings.embedding_dim,
        max_retries=settings.gemini_max_retries,
        retry_base_seconds=settings.gemini_retry_base_seconds,
        retry_max_seconds=settings.gemini_retry_max_seconds,
    )


_LLM_REGISTRY: dict[str, LLMBuilder] = {
    "gemini": _build_gemini_llm,
}

_EMBEDDING_REGISTRY: dict[str, EmbeddingBuilder] = {
    "gemini": _build_gemini_embeddings,
}


def get_llm_provider(settings: Settings | None = None) -> LLMProvider:
    """Instantiate the configured LLMProvider implementation."""
    cfg = settings or get_settings()
    key = cfg.llm_provider.strip().lower()
    builder = _LLM_REGISTRY.get(key)
    if builder is None:
        supported = ", ".join(sorted(_LLM_REGISTRY))
        raise LLMConfigurationError(
            f"Unsupported LLM_PROVIDER={cfg.llm_provider!r}. Supported providers: {supported}."
        )
    return builder(cfg)


def get_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Instantiate the configured EmbeddingProvider implementation."""
    cfg = settings or get_settings()
    key = cfg.embedding_provider.strip().lower()
    builder = _EMBEDDING_REGISTRY.get(key)
    if builder is None:
        supported = ", ".join(sorted(_EMBEDDING_REGISTRY))
        raise LLMConfigurationError(
            f"Unsupported EMBEDDING_PROVIDER={cfg.embedding_provider!r}. "
            f"Supported providers: {supported}."
        )
    return builder(cfg)

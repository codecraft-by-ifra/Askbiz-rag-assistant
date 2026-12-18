"""Provider-agnostic LLM and embedding interfaces and normalized schemas."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class EmbeddingTaskType(str, Enum):
    """Normalized embedding intent used by providers that support task hints."""

    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"
    SEMANTIC_SIMILARITY = "SEMANTIC_SIMILARITY"


class ToolDefinition(BaseModel):
    """Normalized JSON-Schema declaration for an agent tool."""

    name: str
    description: str
    parameters: dict[str, Any]


class ToolCall(BaseModel):
    """Normalized tool invocation emitted by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    """Normalized chat message shared across the agent loop and LLM providers."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None
    tool_response: dict[str, Any] | None = None
    # Opaque provider-specific payload (e.g., Gemini Content with thought_signature)
    provider_payload: Any = Field(default=None, exclude=True)


class TokenUsage(BaseModel):
    """Normalized token accounting returned by an LLM call."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class LLMResponse(BaseModel):
    """Normalized response from a single LLM generation turn."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str = ""
    raw_payload: Any = Field(default=None, exclude=True)


class LLMError(RuntimeError):
    """Base error raised by LLM and embedding providers."""


class LLMConfigurationError(LLMError):
    """Raised when provider settings or credentials are invalid or unsupported."""


class LLMRateLimitError(LLMError):
    """Raised when rate limits (429 / RESOURCE_EXHAUSTED) exhaust retries."""


class LLMTransientError(LLMError):
    """Raised when transient service/network errors exhaust retries."""


class LLMProvider(ABC):
    """Abstract interface for tool-capable chat completion and JSON generation."""

    @abstractmethod
    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition] | None = None,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate a response or tool call(s) from normalized messages."""

    @abstractmethod
    def generate_json(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        response_schema: Any | None = None,
    ) -> Any:
        """Generate and parse a JSON payload for structured tasks such as reranking."""


class EmbeddingProvider(ABC):
    """Abstract interface for dense text embeddings."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the fixed vector dimensionality produced by this provider."""

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate normalized embedding vectors for a batch of document chunks."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Generate a normalized embedding vector for a search query."""

"""Gemini API adapters for LLM tool calling, JSON generation, and embeddings."""

from __future__ import annotations

import json
import logging
import math
import random
import re
import time
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import httpx
from google import genai
from google.genai import errors, types

from app.config import get_settings
from app.llm.base import (
    EmbeddingProvider,
    EmbeddingTaskType,
    LLMConfigurationError,
    LLMError,
    LLMProvider,
    LLMRateLimitError,
    LLMResponse,
    LLMTransientError,
    Message,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
RETRYABLE_STATUS_NAMES: frozenset[str] = frozenset(
    {"RESOURCE_EXHAUSTED", "UNAVAILABLE", "INTERNAL", "DEADLINE_EXCEEDED"}
)
_PLACEHOLDER_KEYS: frozenset[str] = frozenset({"", "your_gemini_api_key_here"})
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


def _extract_error_details(exc: BaseException) -> tuple[int | None, str | None]:
    """Return HTTP status code and canonical status string if present on an exception."""
    raw_code = getattr(exc, "code", None)
    if raw_code is None:
        raw_code = getattr(exc, "status_code", None)
    code = int(raw_code) if isinstance(raw_code, int) else None
    raw_status = getattr(exc, "status", None)
    status = str(raw_status).upper() if raw_status is not None else None
    return code, status


def _is_retryable_error(exc: BaseException) -> bool:
    """Determine whether a Gemini/network exception is transient and safe to retry."""
    if isinstance(
        exc,
        (
            TimeoutError,
            ConnectionError,
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
        ),
    ):
        return True

    code, status = _extract_error_details(exc)
    if code in RETRYABLE_STATUS_CODES:
        return True
    if status in RETRYABLE_STATUS_NAMES:
        return True
    return False


def retry_with_backoff(
    operation: str,
    fn: Callable[[], T],
    *,
    max_retries: int,
    base_seconds: float,
    max_seconds: float,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    log: logging.Logger | None = None,
) -> T:
    """Execute a callable with bounded exponential backoff and jitter on transient errors."""
    jitter_rng = rng or random.Random()
    active_logger = log or logger

    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            code, status = _extract_error_details(exc)
            retryable = _is_retryable_error(exc)

            if not retryable:
                if isinstance(exc, LLMError):
                    raise
                raise LLMError(
                    f"Gemini {operation} failed with non-retryable {type(exc).__name__}"
                    f"{f' (code={code})' if code is not None else ''}: {exc}"
                ) from exc

            if attempt >= max_retries:
                msg = (
                    f"Gemini {operation} failed after {max_retries} retries "
                    f"({type(exc).__name__}"
                    f"{f', code={code}' if code is not None else ''}): {exc}"
                )
                if code == 429 or status == "RESOURCE_EXHAUSTED":
                    raise LLMRateLimitError(msg) from exc
                raise LLMTransientError(msg) from exc

            exp_delay = min(max_seconds, base_seconds * (2**attempt))
            delay_seconds = min(max_seconds, exp_delay * (0.5 + 0.5 * jitter_rng.random()))
            delay_ms = round(delay_seconds * 1000.0, 2)

            active_logger.warning(
                "Retrying Gemini call operation=%s attempt=%d delay_ms=%.2f error_type=%s",
                operation,
                attempt + 1,
                delay_ms,
                type(exc).__name__,
                extra={
                    "operation": operation,
                    "attempt": attempt + 1,
                    "max_retries": max_retries,
                    "delay_ms": delay_ms,
                    "error_type": type(exc).__name__,
                    "status_code": code,
                },
            )
            sleep_fn(delay_seconds)

    raise LLMTransientError(f"Gemini {operation} exited retry loop unexpectedly.")


def _build_genai_client(api_key: str) -> genai.Client:
    """Validate API key and construct a google-genai client."""
    cleaned = api_key.strip()
    if cleaned in _PLACEHOLDER_KEYS:
        raise LLMConfigurationError(
            "GEMINI_API_KEY is missing or still set to the placeholder value in .env."
        )
    return genai.Client(api_key=cleaned)


def _l2_normalize(vector: Sequence[float]) -> list[float]:
    """Return L2-normalized floats (recommended for truncated MRL embeddings)."""
    values = [float(v) for v in vector]
    norm = math.sqrt(sum(v * v for v in values))
    if norm <= 0.0:
        return values
    return [v / norm for v in values]


def _strip_json_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    match = _JSON_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _extract_response_text(response: Any) -> str:
    """Extract visible text from a Gemini response, excluding internal thinking parts."""
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []
        if parts:
            text_chunks = [
                part.text
                for part in parts
                if getattr(part, "text", None) and not getattr(part, "thought", False)
            ]
            return "".join(text_chunks)

    fallback_text = getattr(response, "text", None)
    return fallback_text or ""


def _messages_to_gemini_contents(
    messages: Sequence[Message],
    system_prompt: str | None = None,
) -> tuple[list[types.Content], str | None]:
    """Convert normalized Messages into Gemini Content objects and combined system prompt."""
    system_segments: list[str] = []
    if system_prompt and system_prompt.strip():
        system_segments.append(system_prompt.strip())

    contents: list[types.Content] = []
    pending_tool_parts: list[types.Part] = []

    def _flush_tool_parts() -> None:
        nonlocal pending_tool_parts
        if pending_tool_parts:
            contents.append(types.Content(role="user", parts=pending_tool_parts))
            pending_tool_parts = []

    for msg in messages:
        if msg.role == "system":
            if msg.content.strip():
                system_segments.append(msg.content.strip())
            continue

        if msg.role == "tool":
            payload: dict[str, Any]
            if msg.tool_response is not None:
                payload = {"result": msg.tool_response}
            else:
                payload = {"result": msg.content}
            pending_tool_parts.append(
                types.Part.from_function_response(
                    name=msg.tool_name or "unknown_tool",
                    response=payload,
                )
            )
            continue

        _flush_tool_parts()

        if msg.role == "user":
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=msg.content)],
                )
            )
            continue

        # Assistant / model turn
        if isinstance(msg.provider_payload, types.Content):
            contents.append(msg.provider_payload)
            continue

        model_parts: list[types.Part] = []
        if msg.content:
            model_parts.append(types.Part.from_text(text=msg.content))
        for tc in msg.tool_calls:
            model_parts.append(
                types.Part.from_function_call(name=tc.name, args=dict(tc.arguments))
            )
        if not model_parts:
            model_parts.append(types.Part.from_text(text=""))
        contents.append(types.Content(role="model", parts=model_parts))

    _flush_tool_parts()
    combined_system = "\n\n".join(system_segments) if system_segments else None
    return contents, combined_system


def _to_gemini_tools(tools: Sequence[ToolDefinition] | None) -> list[types.Tool] | None:
    """Convert normalized ToolDefinitions into Gemini Tool declarations."""
    if not tools:
        return None
    declarations = [
        types.FunctionDeclaration(
            name=tool.name,
            description=tool.description,
            parameters_json_schema=tool.parameters,
        )
        for tool in tools
    ]
    return [types.Tool(function_declarations=declarations)]


def _parse_llm_response(response: Any, model_name: str) -> LLMResponse:
    """Normalize a google-genai GenerateContentResponse into LLMResponse."""
    candidates = getattr(response, "candidates", None) or []
    candidate = candidates[0] if candidates else None
    raw_content = getattr(candidate, "content", None) if candidate else None

    tool_calls: list[ToolCall] = []
    parts = getattr(raw_content, "parts", None) or []
    for idx, part in enumerate(parts):
        fc = getattr(part, "function_call", None)
        if fc is not None:
            call_id = getattr(fc, "id", None) or f"call_{idx}"
            tool_calls.append(
                ToolCall(
                    id=str(call_id),
                    name=str(fc.name),
                    arguments=dict(fc.args or {}),
                )
            )

    if not tool_calls:
        top_level_calls = getattr(response, "function_calls", None) or []
        for idx, fc in enumerate(top_level_calls):
            call_id = getattr(fc, "id", None) or f"call_{idx}"
            tool_calls.append(
                ToolCall(
                    id=str(call_id),
                    name=str(fc.name),
                    arguments=dict(fc.args or {}),
                )
            )

    usage_meta = getattr(response, "usage_metadata", None)
    usage = TokenUsage(
        input_tokens=int(getattr(usage_meta, "prompt_token_count", 0) or 0),
        output_tokens=int(getattr(usage_meta, "candidates_token_count", 0) or 0),
        total_tokens=int(getattr(usage_meta, "total_token_count", 0) or 0),
    )

    finish_reason = getattr(candidate, "finish_reason", None) if candidate else None
    return LLMResponse(
        text=_extract_response_text(response),
        tool_calls=tool_calls,
        finish_reason=str(finish_reason) if finish_reason is not None else None,
        usage=usage,
        model=model_name,
        raw_payload=raw_content,
    )


class GeminiLLMProvider(LLMProvider):
    """Gemini chat & tool-calling adapter wrapped in exponential backoff + jitter."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        max_retries: int | None = None,
        retry_base_seconds: float | None = None,
        retry_max_seconds: float | None = None,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        settings = get_settings()
        self._model = model or settings.gemini_model
        self._max_retries = settings.gemini_max_retries if max_retries is None else max_retries
        self._retry_base_seconds = (
            settings.gemini_retry_base_seconds
            if retry_base_seconds is None
            else retry_base_seconds
        )
        self._retry_max_seconds = (
            settings.gemini_retry_max_seconds
            if retry_max_seconds is None
            else retry_max_seconds
        )
        self._sleep_fn = sleep_fn
        self._rng = rng
        self._client = (
            client
            if client is not None
            else _build_genai_client(settings.gemini_api_key if api_key is None else api_key)
        )

    @property
    def model_name(self) -> str:
        """Return the configured Gemini model identifier."""
        return self._model

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition] | None = None,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        contents, combined_system = _messages_to_gemini_contents(messages, system_prompt)
        gemini_tools = _to_gemini_tools(tools)

        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
        }
        if combined_system:
            config_kwargs["system_instruction"] = combined_system
        if gemini_tools:
            config_kwargs["tools"] = gemini_tools
        if max_output_tokens is not None:
            config_kwargs["max_output_tokens"] = max_output_tokens

        config = types.GenerateContentConfig(**config_kwargs)

        response = retry_with_backoff(
            "generate_content",
            lambda: self._client.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            ),
            max_retries=self._max_retries,
            base_seconds=self._retry_base_seconds,
            max_seconds=self._retry_max_seconds,
            sleep_fn=self._sleep_fn,
            rng=self._rng,
        )
        return _parse_llm_response(response, self._model)

    def generate_json(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        response_schema: Any | None = None,
    ) -> Any:
        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "response_mime_type": "application/json",
        }
        if system_prompt and system_prompt.strip():
            config_kwargs["system_instruction"] = system_prompt.strip()
        if response_schema is not None:
            config_kwargs["response_schema"] = response_schema

        config = types.GenerateContentConfig(**config_kwargs)

        response = retry_with_backoff(
            "generate_json",
            lambda: self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=config,
            ),
            max_retries=self._max_retries,
            base_seconds=self._retry_base_seconds,
            max_seconds=self._retry_max_seconds,
            sleep_fn=self._sleep_fn,
            rng=self._rng,
        )
        raw_text = _extract_response_text(response)
        cleaned = _strip_json_fences(raw_text)
        if not cleaned:
            raise LLMError("Gemini generate_json returned an empty response.")
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise LLMError(f"Gemini generate_json returned invalid JSON: {exc}") from exc


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Gemini embedding adapter respecting EMBEDDING_DIM and retry/backoff limits."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        output_dimensionality: int | None = None,
        batch_size: int = 100,
        max_retries: int | None = None,
        retry_base_seconds: float | None = None,
        retry_max_seconds: float | None = None,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        settings = get_settings()
        self._model = model or settings.gemini_embedding_model
        self._dimension = (
            settings.embedding_dim if output_dimensionality is None else output_dimensionality
        )
        if self._dimension < 1 or self._dimension > 2000:
            raise LLMConfigurationError(
                f"EMBEDDING_DIM={self._dimension} must be between 1 and 2000 for pgvector HNSW."
            )
        self._batch_size = max(1, batch_size)
        self._max_retries = settings.gemini_max_retries if max_retries is None else max_retries
        self._retry_base_seconds = (
            settings.gemini_retry_base_seconds
            if retry_base_seconds is None
            else retry_base_seconds
        )
        self._retry_max_seconds = (
            settings.gemini_retry_max_seconds
            if retry_max_seconds is None
            else retry_max_seconds
        )
        self._sleep_fn = sleep_fn
        self._rng = rng
        self._client = (
            client
            if client is not None
            else _build_genai_client(settings.gemini_api_key if api_key is None else api_key)
        )

    @property
    def dimension(self) -> int:
        """Return configured embedding vector dimension."""
        return self._dimension

    def _embed_batch(
        self,
        contents: Sequence[str] | str,
        task_type: EmbeddingTaskType,
        operation: str,
    ) -> list[list[float]]:
        config = types.EmbedContentConfig(
            task_type=task_type.value,
            output_dimensionality=self._dimension,
        )
        response = retry_with_backoff(
            operation,
            lambda: self._client.models.embed_content(
                model=self._model,
                contents=list(contents) if not isinstance(contents, str) else contents,
                config=config,
            ),
            max_retries=self._max_retries,
            base_seconds=self._retry_base_seconds,
            max_seconds=self._retry_max_seconds,
            sleep_fn=self._sleep_fn,
            rng=self._rng,
        )
        embeddings = getattr(response, "embeddings", None) or []
        vectors: list[list[float]] = []
        for emb in embeddings:
            values = _l2_normalize(emb.values)
            if len(values) != self._dimension:
                raise LLMError(
                    f"Expected embedding dimension {self._dimension}, got {len(values)}."
                )
            vectors.append(values)
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            vectors = self._embed_batch(
                batch,
                EmbeddingTaskType.RETRIEVAL_DOCUMENT,
                operation="embed_documents",
            )
            if len(vectors) != len(batch):
                raise LLMError(
                    f"Expected {len(batch)} document embeddings, got {len(vectors)}."
                )
            all_vectors.extend(vectors)
        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        vectors = self._embed_batch(
            text,
            EmbeddingTaskType.RETRIEVAL_QUERY,
            operation="embed_query",
        )
        if not vectors:
            raise LLMError("Gemini embed_query returned no embedding vectors.")
        return vectors[0]

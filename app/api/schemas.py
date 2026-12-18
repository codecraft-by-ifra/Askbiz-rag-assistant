"""Pydantic API schemas and SSE formatting helpers."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ChatMessage(BaseModel):
    """Single historical chat turn supplied by the client."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=16000)

    @field_validator("content")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Chat message content cannot be blank.")
        return cleaned


class ChatRequest(BaseModel):
    """Request payload for POST /chat."""

    message: str = Field(..., min_length=1, max_length=8000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)

    @field_validator("message")
    @classmethod
    def _strip_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message cannot be blank.")
        return cleaned


class IngestedDocumentInfo(BaseModel):
    """Per-file summary produced by document ingestion."""

    source_file: str
    chunk_count: int
    total_tokens: int | None = None


class IngestResponse(BaseModel):
    """Response payload for POST /documents/ingest."""

    files_processed: int
    chunks_stored: int
    documents: list[IngestedDocumentInfo] = Field(default_factory=list)


class DocumentSummary(BaseModel):
    """Indexed document statistics returned by GET /documents."""

    source_file: str
    chunk_count: int
    total_tokens: int
    last_ingested_at: datetime | None = None


class DocumentsListResponse(BaseModel):
    """Response payload for GET /documents."""

    documents: list[DocumentSummary] = Field(default_factory=list)
    total_documents: int
    total_chunks: int


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: Literal["ok", "degraded"]
    api: bool = True
    postgres: bool
    pgvector: bool
    readonly_role: bool


def format_sse(event: str, data: dict[str, Any]) -> str:
    """Serialize an event name and JSON dictionary into a standard SSE frame."""
    payload = json.dumps(data, default=str, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"

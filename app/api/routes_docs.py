"""Policy document listing and ingestion endpoints."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.schemas import DocumentsListResponse, DocumentSummary, IngestResponse
from app.db.models import DocumentChunk
from app.db.session import get_rw_db
from app.llm.base import LLMConfigurationError, LLMRateLimitError
from app.rag.ingest import ingest_documents

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

IngestRunner = Callable[[], dict[str, Any]]


def get_ingest_runner() -> IngestRunner:
    """Dependency provider for policy document ingestion."""
    return ingest_documents


@router.post("/ingest", response_model=IngestResponse)
def ingest_policies_endpoint(
    ingest_runner: IngestRunner = Depends(get_ingest_runner),
) -> IngestResponse:
    """Trigger idempotent chunking, embedding, and upsert of docs/policies/*.md."""
    try:
        summary = ingest_runner()
        return IngestResponse(**summary)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Policy documents directory was not found.",
        ) from exc
    except LLMConfigurationError as exc:
        logger.warning("Ingestion configuration error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Embedding provider is not configured. Check GEMINI_API_KEY.",
        ) from exc
    except LLMRateLimitError as exc:
        logger.warning("Ingestion rate limit error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Embedding API rate limit reached. Please retry shortly.",
        ) from exc
    except Exception as exc:
        logger.exception("Document ingestion failed unexpectedly (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document ingestion failed due to an internal error.",
        ) from exc


@router.get("", response_model=DocumentsListResponse)
def list_documents_endpoint(
    db: Session = Depends(get_rw_db),
) -> DocumentsListResponse:
    """List ingested policy documents with chunk counts and latest ingestion timestamp."""
    stmt = (
        select(
            DocumentChunk.source_file,
            func.count(DocumentChunk.id).label("chunk_count"),
            func.coalesce(func.sum(DocumentChunk.token_count), 0).label("total_tokens"),
            func.max(DocumentChunk.created_at).label("last_ingested_at"),
        )
        .group_by(DocumentChunk.source_file)
        .order_by(DocumentChunk.source_file.asc())
    )
    rows = db.execute(stmt).all()

    documents = [
        DocumentSummary(
            source_file=str(row.source_file),
            chunk_count=int(row.chunk_count),
            total_tokens=int(row.total_tokens),
            last_ingested_at=row.last_ingested_at,
        )
        for row in rows
    ]
    return DocumentsListResponse(
        documents=documents,
        total_documents=len(documents),
        total_chunks=sum(doc.chunk_count for doc in documents),
    )

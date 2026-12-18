"""Document search tool wrapping hybrid RAG retrieval into JSON-safe dicts."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from app.config import get_settings
from app.rag.reranker import RetrievedChunk
from app.rag.retriever import RetrievalMode, retrieve

logger = logging.getLogger(__name__)


def _chunk_to_dict(chunk: RetrievedChunk) -> dict[str, Any]:
    """Serialize a RetrievedChunk into a JSON-safe tool and SSE payload."""
    primary_score = (
        chunk.rerank_score
        if chunk.rerank_score is not None
        else (
            chunk.rrf_score
            if chunk.rrf_score
            else (
                chunk.vector_score
                if chunk.vector_score is not None
                else (chunk.fts_score or 0.0)
            )
        )
    )
    return {
        "source_file": chunk.source_file,
        "chunk_index": chunk.chunk_index,
        "content": chunk.content,
        "section": str(chunk.metadata.get("section", "")),
        "score": round(float(primary_score), 6),
        "fts_rank": chunk.fts_rank,
        "fts_score": round(float(chunk.fts_score), 6) if chunk.fts_score is not None else None,
        "vector_rank": chunk.vector_rank,
        "vector_score": (
            round(float(chunk.vector_score), 6) if chunk.vector_score is not None else None
        ),
        "rrf_score": round(float(chunk.rrf_score), 6),
        "rerank_score": (
            round(float(chunk.rerank_score), 6) if chunk.rerank_score is not None else None
        ),
    }


def search_documents(
    query: str,
    *,
    top_k: int | None = None,
    mode: RetrievalMode = "hybrid",
    use_reranker: bool | None = None,
    retrieve_fn: Callable[..., list[RetrievedChunk]] | None = None,
) -> dict[str, Any]:
    """Search AskBiz policy markdown documents via hybrid FTS + pgvector + RRF."""
    if not isinstance(query, str) or not query.strip():
        return {
            "query": query if isinstance(query, str) else "",
            "chunks": [],
            "chunk_count": 0,
            "error": "Search query cannot be empty.",
        }

    cleaned_query = query.strip()
    settings = get_settings()
    effective_top_k = settings.rag_top_k if top_k is None else top_k
    retriever = retrieve_fn or retrieve

    try:
        results = retriever(
            cleaned_query,
            top_k=effective_top_k,
            mode=mode,
            use_reranker=use_reranker,
        )
        serialized = [_chunk_to_dict(chunk) for chunk in results]
        return {
            "query": cleaned_query,
            "chunks": serialized,
            "chunk_count": len(serialized),
            "error": None,
        }
    except Exception as exc:
        logger.warning("search_documents failed (%s): %s", type(exc).__name__, exc)
        return {
            "query": cleaned_query,
            "chunks": [],
            "chunk_count": 0,
            "error": f"Document search failed ({type(exc).__name__}).",
        }

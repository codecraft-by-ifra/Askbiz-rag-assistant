"""Hybrid RAG retriever combining PostgreSQL FTS, pgvector cosine search, and RRF."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import DocumentChunk
from app.db.session import rw_session
from app.llm.base import EmbeddingProvider
from app.llm.factory import get_embedding_provider
from app.rag.reranker import GeminiReranker, Reranker, RetrievedChunk

RetrievalMode = Literal["fts", "vector", "hybrid"]


def fts_search(
    query: str,
    top_k: int = 10,
    *,
    session: Session | None = None,
) -> list[RetrievedChunk]:
    """Search document_chunks via PostgreSQL full-text search (ts_rank_cd + plainto_tsquery)."""
    cleaned = query.strip()
    if not cleaned or top_k <= 0:
        return []

    def _run(db: Session) -> list[RetrievedChunk]:
        ts_query = func.plainto_tsquery("english", cleaned)
        score_expr = func.ts_rank_cd(DocumentChunk.search_tsv, ts_query).label("fts_score")
        stmt = (
            select(
                DocumentChunk.id,
                DocumentChunk.source_file,
                DocumentChunk.chunk_index,
                DocumentChunk.content,
                DocumentChunk.chunk_metadata,
                score_expr,
            )
            .where(DocumentChunk.search_tsv.op("@@")(ts_query))
            .order_by(score_expr.desc(), DocumentChunk.id.asc())
            .limit(top_k)
        )
        rows = db.execute(stmt).all()
        return [
            RetrievedChunk(
                id=int(row.id),
                source_file=str(row.source_file),
                chunk_index=int(row.chunk_index),
                content=str(row.content),
                metadata=dict(row.chunk_metadata or {}),
                fts_rank=idx,
                fts_score=float(row.fts_score),
            )
            for idx, row in enumerate(rows, start=1)
        ]

    if session is not None:
        return _run(session)
    with rw_session() as managed_session:
        return _run(managed_session)


def vector_search(
    query_embedding: Sequence[float],
    top_k: int = 10,
    *,
    session: Session | None = None,
) -> list[RetrievedChunk]:
    """Search document_chunks via pgvector cosine similarity (1 - (embedding <=> vec))."""
    if not query_embedding or top_k <= 0:
        return []

    vec_list = [float(x) for x in query_embedding]

    def _run(db: Session) -> list[RetrievedChunk]:
        distance_expr = DocumentChunk.embedding.cosine_distance(vec_list).label("distance")
        stmt = (
            select(
                DocumentChunk.id,
                DocumentChunk.source_file,
                DocumentChunk.chunk_index,
                DocumentChunk.content,
                DocumentChunk.chunk_metadata,
                distance_expr,
            )
            .order_by(distance_expr.asc(), DocumentChunk.id.asc())
            .limit(top_k)
        )
        rows = db.execute(stmt).all()
        return [
            RetrievedChunk(
                id=int(row.id),
                source_file=str(row.source_file),
                chunk_index=int(row.chunk_index),
                content=str(row.content),
                metadata=dict(row.chunk_metadata or {}),
                vector_rank=idx,
                vector_score=1.0 - float(row.distance),
            )
            for idx, row in enumerate(rows, start=1)
        ]

    if session is not None:
        return _run(session)
    with rw_session() as managed_session:
        return _run(managed_session)


def reciprocal_rank_fusion(
    fts_results: Sequence[RetrievedChunk],
    vector_results: Sequence[RetrievedChunk],
    k: int = 60,
) -> list[RetrievedChunk]:
    """Merge ranked FTS and vector lists using Reciprocal Rank Fusion (1 / (k + rank))."""
    if k < 0:
        raise ValueError("RRF smoothing constant k must be >= 0.")

    merged: dict[int, RetrievedChunk] = {}

    for idx, chunk in enumerate(fts_results, start=1):
        rank = chunk.fts_rank if chunk.fts_rank is not None else idx
        contribution = 1.0 / (k + rank)
        existing = merged.get(chunk.id)
        if existing is None:
            merged[chunk.id] = chunk.model_copy(
                update={
                    "fts_rank": rank,
                    "rrf_score": contribution,
                }
            )
        else:
            existing.fts_rank = rank
            existing.fts_score = chunk.fts_score
            existing.rrf_score += contribution

    for idx, chunk in enumerate(vector_results, start=1):
        rank = chunk.vector_rank if chunk.vector_rank is not None else idx
        contribution = 1.0 / (k + rank)
        existing = merged.get(chunk.id)
        if existing is None:
            merged[chunk.id] = chunk.model_copy(
                update={
                    "vector_rank": rank,
                    "rrf_score": contribution,
                }
            )
        else:
            existing.vector_rank = rank
            existing.vector_score = chunk.vector_score
            existing.rrf_score += contribution

    def _sort_key(item: RetrievedChunk) -> tuple[float, int, int]:
        best_rank = min(
            item.fts_rank if item.fts_rank is not None else 10**9,
            item.vector_rank if item.vector_rank is not None else 10**9,
        )
        return (-item.rrf_score, best_rank, item.id)

    return sorted(merged.values(), key=_sort_key)


def retrieve(
    query: str,
    top_k: int | None = None,
    mode: RetrievalMode = "hybrid",
    use_reranker: bool | None = None,
    *,
    embedding_provider: EmbeddingProvider | None = None,
    reranker: Reranker | None = None,
    session: Session | None = None,
) -> list[RetrievedChunk]:
    """Retrieve relevant policy chunks using fts, vector, or hybrid (+ optional reranker)."""
    cleaned = query.strip()
    if not cleaned:
        return []

    settings = get_settings()
    effective_top_k = settings.rag_top_k if top_k is None else top_k
    if effective_top_k <= 0:
        return []

    if mode not in ("fts", "vector", "hybrid"):
        raise ValueError(f"Invalid retrieval mode={mode!r}; expected 'fts', 'vector', or 'hybrid'.")

    if mode == "fts":
        return fts_search(cleaned, top_k=effective_top_k, session=session)

    provider = embedding_provider or get_embedding_provider(settings)
    query_vec = provider.embed_query(cleaned)

    if mode == "vector":
        return vector_search(query_vec, top_k=effective_top_k, session=session)

    rerank_enabled = settings.rag_use_reranker if use_reranker is None else use_reranker
    candidate_k = max(effective_top_k, settings.rag_rrf_candidate_k)

    fts_results = fts_search(cleaned, top_k=candidate_k, session=session)
    vector_results = vector_search(query_vec, top_k=candidate_k, session=session)
    fused = reciprocal_rank_fusion(fts_results, vector_results, k=60)
    candidates = fused[:candidate_k]

    if rerank_enabled and candidates:
        active_reranker = reranker or GeminiReranker(max_candidates=candidate_k)
        return active_reranker.rerank(cleaned, candidates, top_k=effective_top_k)

    return candidates[:effective_top_k]


__all__ = [
    "RetrievalMode",
    "RetrievedChunk",
    "fts_search",
    "reciprocal_rank_fusion",
    "retrieve",
    "vector_search",
]

"""Idempotent markdown policy ingestion into PostgreSQL document_chunks."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import DocumentChunk
from app.db.session import init_db, rw_session
from app.llm.base import EmbeddingProvider
from app.llm.factory import get_embedding_provider
from app.rag.chunker import ChunkRecord, chunk_markdown

logger = logging.getLogger(__name__)

DEFAULT_POLICIES_DIR = Path(__file__).resolve().parents[2] / "docs" / "policies"


def _embed_in_batches(
    chunks: Sequence[ChunkRecord],
    embedding_provider: EmbeddingProvider,
    batch_size: int,
) -> list[list[float]]:
    """Embed chunk contents in rate-limit-friendly batches."""
    if not chunks:
        return []

    vectors: list[list[float]] = []
    step = max(1, batch_size)
    for start in range(0, len(chunks), step):
        batch_texts = [c.content for c in chunks[start : start + step]]
        batch_vectors = embedding_provider.embed_documents(batch_texts)
        if len(batch_vectors) != len(batch_texts):
            raise RuntimeError(
                f"Embedding count mismatch: expected {len(batch_texts)}, got {len(batch_vectors)}."
            )
        vectors.extend(batch_vectors)
    return vectors


def _replace_document_chunks(
    session: Session,
    source_file: str,
    chunks: Sequence[ChunkRecord],
    vectors: Sequence[list[float]],
) -> int:
    """Atomically delete stale chunks for source_file and insert fresh chunks."""
    session.execute(
        delete(DocumentChunk).where(DocumentChunk.source_file == source_file)
    )
    rows = [
        DocumentChunk(
            source_file=chunk.source_file,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            token_count=chunk.token_count,
            embedding=vector,
            chunk_metadata=chunk.metadata,
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    session.add_all(rows)
    session.flush()
    return len(rows)


def ingest_documents(
    docs_dir: Path | str | None = None,
    *,
    embedding_provider: EmbeddingProvider | None = None,
    session: Session | None = None,
    embed_batch_size: int = 32,
) -> dict[str, Any]:
    """Read policy markdown files, chunk, embed, and idempotently store in Postgres."""
    settings = get_settings()
    target_dir = Path(docs_dir) if docs_dir is not None else DEFAULT_POLICIES_DIR
    if not target_dir.exists() or not target_dir.is_dir():
        raise FileNotFoundError(f"Policy documents directory not found: {target_dir}")

    md_files = sorted(target_dir.glob("*.md"), key=lambda p: p.name.lower())
    provider = embedding_provider or get_embedding_provider(settings)

    chunked_docs: list[tuple[str, list[ChunkRecord]]] = []
    all_chunks: list[ChunkRecord] = []

    for file_path in md_files:
        raw_text = file_path.read_text(encoding="utf-8")
        if not raw_text.strip():
            logger.warning("Skipping empty policy markdown file: %s", file_path.name)
            continue

        chunks = chunk_markdown(
            raw_text,
            source_file=file_path.name,
            chunk_size_tokens=settings.rag_chunk_size_tokens,
            chunk_overlap_tokens=settings.rag_chunk_overlap_tokens,
        )
        if not chunks:
            logger.warning("No chunks produced for policy file: %s", file_path.name)
            continue

        chunked_docs.append((file_path.name, chunks))
        all_chunks.extend(chunks)

    # Generate embeddings in batches before mutating the DB so failed API calls
    # leave existing indexed rows intact and minimize free-tier API requests.
    all_vectors = _embed_in_batches(all_chunks, provider, batch_size=embed_batch_size)

    prepared_docs: list[tuple[str, list[ChunkRecord], list[list[float]]]] = []
    cursor = 0
    for source_file, chunks in chunked_docs:
        count = len(chunks)
        prepared_docs.append((source_file, chunks, all_vectors[cursor : cursor + count]))
        cursor += count

    documents_summary: list[dict[str, Any]] = []
    total_chunks = 0

    if session is not None:
        for source_file, chunks, vectors in prepared_docs:
            stored = _replace_document_chunks(session, source_file, chunks, vectors)
            total_chunks += stored
            documents_summary.append(
                {
                    "source_file": source_file,
                    "chunk_count": stored,
                    "total_tokens": sum(c.token_count for c in chunks),
                }
            )
    else:
        init_db()
        with rw_session() as managed_session:
            for source_file, chunks, vectors in prepared_docs:
                stored = _replace_document_chunks(managed_session, source_file, chunks, vectors)
                total_chunks += stored
                documents_summary.append(
                    {
                        "source_file": source_file,
                        "chunk_count": stored,
                        "total_tokens": sum(c.token_count for c in chunks),
                    }
                )

    return {
        "files_processed": len(documents_summary),
        "chunks_stored": total_chunks,
        "documents": documents_summary,
    }

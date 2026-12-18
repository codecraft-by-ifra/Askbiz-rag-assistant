"""CLI wrapper to chunk, embed, and ingest policy markdown files."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from app.config import get_settings
from app.rag.chunker import chunk_markdown
from app.rag.ingest import DEFAULT_POLICIES_DIR, ingest_documents


def _run_dry_run(docs_dir: Path) -> None:
    """Chunk markdown files locally without calling Gemini embeddings or Postgres."""
    settings = get_settings()
    if not docs_dir.exists() or not docs_dir.is_dir():
        raise FileNotFoundError(f"Policy documents directory not found: {docs_dir}")

    md_files = sorted(docs_dir.glob("*.md"), key=lambda p: p.name.lower())
    total_chunks = 0
    processed = 0

    print(
        f"Dry-run chunking {docs_dir} "
        f"(chunk_size={settings.rag_chunk_size_tokens}, overlap={settings.rag_chunk_overlap_tokens}):"
    )
    for path in md_files:
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            print(f"  - {path.name}: skipped (empty)")
            continue
        chunks = chunk_markdown(
            text,
            source_file=path.name,
            chunk_size_tokens=settings.rag_chunk_size_tokens,
            chunk_overlap_tokens=settings.rag_chunk_overlap_tokens,
        )
        processed += 1
        total_chunks += len(chunks)
        token_counts = [c.token_count for c in chunks]
        print(f"  - {path.name}: {len(chunks)} chunks, tokens={token_counts}")

    print(f"Total: {processed} files, {total_chunks} chunks (no API calls or DB writes).")


def main() -> None:
    """Parse CLI arguments and run policy ingestion."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Ingest AskBiz policy markdown files into pgvector document_chunks."
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=DEFAULT_POLICIES_DIR,
        help=f"Directory containing *.md policy files (default: {DEFAULT_POLICIES_DIR}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chunk files locally and report token counts without embedding or DB writes.",
    )
    args = parser.parse_args()

    if args.dry_run:
        _run_dry_run(args.docs_dir)
        return

    summary = ingest_documents(docs_dir=args.docs_dir)
    print(
        f"Ingested {summary['files_processed']} policy files "
        f"({summary['chunks_stored']} total chunks stored):"
    )
    for doc in summary["documents"]:
        print(
            f"  - {doc['source_file']}: {doc['chunk_count']} chunks "
            f"({doc['total_tokens']} tokens)"
        )


if __name__ == "__main__":
    main()

"""Reranker interfaces, RetrievedChunk schema, and Gemini LLM-based reranker."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from app.config import get_settings
from app.llm.base import LLMProvider
from app.llm.factory import get_llm_provider

logger = logging.getLogger(__name__)

_RERANK_SYSTEM_PROMPT = (
    "You are a search relevance reranker for an e-commerce store's policy knowledge base. "
    "Given a user query and candidate document chunks identified by integer IDs, return ONLY a "
    "JSON array of the candidate IDs ordered from MOST relevant to LEAST relevant for answering "
    "the query. Only include IDs that exist in the candidates list."
)


class RetrievedChunk(BaseModel):
    """Normalized document chunk returned across FTS, vector, RRF, and reranker stages."""

    id: int
    source_file: str
    chunk_index: int
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    fts_rank: int | None = None
    fts_score: float | None = None
    vector_rank: int | None = None
    vector_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None


class Reranker(ABC):
    """Abstract reranker interface allowing future swap to local cross-encoders."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Reorder candidate chunks by relevance to query and return up to top_k."""


def _build_rerank_prompt(query: str, candidates: list[RetrievedChunk], top_k: int) -> str:
    """Format query and candidate chunks into a single compact JSON-ranking prompt."""
    lines = [
        f"Query: {query.strip()}",
        f"Select and order the top {min(top_k, len(candidates))} most relevant candidate IDs "
        f"(or all {len(candidates)} in descending relevance order).",
        "",
        "Candidates:",
    ]
    for chunk in candidates:
        section = chunk.metadata.get("section", "")
        header = f"[ID={chunk.id} | source={chunk.source_file}#{chunk.chunk_index}"
        if section:
            header += f" | section={section}"
        header += "]"
        lines.append(header)
        lines.append(chunk.content.strip())
        lines.append("---")

    lines.append(
        "Respond with a JSON array of integer candidate IDs only, e.g. [12, 4, 9]."
    )
    return "\n".join(lines)


def _extract_ranked_ids(payload: Any, valid_ids: set[int]) -> list[int]:
    """Validate and extract ordered integer candidate IDs from LLM JSON output."""
    raw_list: Any
    if isinstance(payload, list):
        raw_list = payload
    elif isinstance(payload, dict):
        for key in ("ranked_ids", "ids", "ranked", "results"):
            if key in payload:
                raw_list = payload[key]
                break
        else:
            raise ValueError(f"Reranker JSON object missing ranked ID list: {list(payload.keys())}")
    else:
        raise ValueError(f"Reranker expected JSON array of IDs, got {type(payload).__name__}.")

    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError("Reranker returned an empty or non-list ranking.")

    seen: set[int] = set()
    ordered_ids: list[int] = []
    for item in raw_list:
        if isinstance(item, dict) and "id" in item:
            item = item["id"]
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"Reranker returned non-integer candidate ID: {item!r}")
        if item not in valid_ids:
            raise ValueError(f"Reranker returned unknown candidate ID: {item}")
        if item not in seen:
            seen.add(item)
            ordered_ids.append(item)

    if not ordered_ids:
        raise ValueError("Reranker produced zero valid candidate IDs.")
    return ordered_ids


class GeminiReranker(Reranker):
    """Single-call Gemini JSON reranker with automatic fallback to RRF order."""

    def __init__(
        self,
        *,
        llm_provider: LLMProvider | None = None,
        max_candidates: int | None = None,
    ) -> None:
        settings = get_settings()
        self._llm_provider = llm_provider
        self._max_candidates = (
            settings.rag_rrf_candidate_k if max_candidates is None else max_candidates
        )

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not chunks or top_k <= 0:
            return []

        candidates = list(chunks[: max(1, self._max_candidates)])
        if len(candidates) <= 1 or not query.strip():
            return [c.model_copy() for c in candidates[:top_k]]

        candidate_by_id = {c.id: c for c in candidates}
        prompt = _build_rerank_prompt(query, candidates, top_k=top_k)

        try:
            provider = self._llm_provider or get_llm_provider()
            payload = provider.generate_json(
                prompt=prompt,
                system_prompt=_RERANK_SYSTEM_PROMPT,
                temperature=0.0,
                response_schema=list[int],
            )
            ranked_ids = _extract_ranked_ids(payload, valid_ids=set(candidate_by_id.keys()))
        except Exception as exc:
            logger.warning(
                "GeminiReranker failed (%s: %s); falling back to original RRF ordering.",
                type(exc).__name__,
                exc,
            )
            return [c.model_copy() for c in candidates[:top_k]]

        reranked: list[RetrievedChunk] = []
        chosen_ids: set[int] = set()
        total_ranked = len(ranked_ids)

        for rank_idx, chunk_id in enumerate(ranked_ids):
            if len(reranked) >= top_k:
                break
            score = round(1.0 - (rank_idx / max(1, total_ranked)), 4)
            reranked.append(
                candidate_by_id[chunk_id].model_copy(update={"rerank_score": score})
            )
            chosen_ids.add(chunk_id)

        # Backfill from remaining RRF candidates if the LLM returned fewer than top_k IDs
        if len(reranked) < top_k:
            for chunk in candidates:
                if chunk.id not in chosen_ids:
                    reranked.append(chunk.model_copy())
                    if len(reranked) >= top_k:
                        break

        return reranked

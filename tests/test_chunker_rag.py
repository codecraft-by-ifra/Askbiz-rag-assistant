"""Unit tests for markdown chunking, hybrid RRF fusion, and GeminiReranker fallback."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from app.llm.base import EmbeddingProvider, LLMError, LLMProvider, LLMResponse
from app.rag.chunker import chunk_markdown, count_tokens
from app.rag.reranker import GeminiReranker, RetrievedChunk
from app.rag.retriever import fts_search, reciprocal_rank_fusion, retrieve, vector_search


class _FakeEmbeddingProvider(EmbeddingProvider):
    def __init__(self, dim: int = 4) -> None:
        self._dim = dim
        self.queries: list[str] = []

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * (self._dim - 1) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [1.0] + [0.0] * (self._dim - 1)


class _FakeRerankLLM(LLMProvider):
    def __init__(self, response_or_exc: Any) -> None:
        self._response_or_exc = response_or_exc
        self.call_count = 0

    def generate(self, *args: Any, **kwargs: Any) -> LLMResponse:
        return LLMResponse()

    def generate_json(self, *args: Any, **kwargs: Any) -> Any:
        self.call_count += 1
        if isinstance(self._response_or_exc, Exception):
            raise self._response_or_exc
        return self._response_or_exc


class TestMarkdownChunker:
    def test_empty_or_whitespace_returns_empty_list(self) -> None:
        assert chunk_markdown("", source_file="empty.md") == []
        assert chunk_markdown("   \n\t\n ", source_file="blank.md") == []

    def test_invalid_chunk_parameters_raise_value_error(self) -> None:
        with pytest.raises(ValueError):
            chunk_markdown("hello", source_file="a.md", chunk_size_tokens=0)
        with pytest.raises(ValueError):
            chunk_markdown("hello", source_file="a.md", chunk_overlap_tokens=-1)
        with pytest.raises(ValueError):
            chunk_markdown("hello", source_file="a.md", chunk_size_tokens=100, chunk_overlap_tokens=100)

    def test_heading_attached_and_metadata_populated(self) -> None:
        md = (
            "# Store Policy\n\n"
            "## Returns\n\n"
            "Customers may return unopened items within 30 calendar days.\n\n"
            "## Shipping\n\n"
            "Standard shipping is free on orders over $75.00."
        )
        chunks = chunk_markdown(
            md,
            source_file="policy.md",
            chunk_size_tokens=25,
            chunk_overlap_tokens=5,
        )
        assert len(chunks) >= 2
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
        assert all(0 < c.token_count <= 25 for c in chunks)
        assert chunks[0].metadata["source_file"] == "policy.md"
        assert chunks[0].metadata["heading_path"] != ""
        # Headings should not be orphaned without body text
        assert "## Returns" in chunks[0].content and "30 calendar days" in chunks[0].content

    def test_oversized_single_line_falls_back_to_token_slicer(self) -> None:
        giant_line = "askbizpolicyword " * 260
        chunks = chunk_markdown(
            giant_line,
            source_file="giant.md",
            chunk_size_tokens=80,
            chunk_overlap_tokens=15,
        )
        assert len(chunks) >= 3
        assert all(0 < c.token_count <= 80 for c in chunks)
        assert count_tokens(chunks[0].content) == chunks[0].token_count


class TestRetrieverAndRRF:
    def test_reciprocal_rank_fusion_math_and_tie_breaking(self) -> None:
        fts = [
            RetrievedChunk(id=10, source_file="a.md", chunk_index=0, content="A0", fts_rank=1, fts_score=0.9),
            RetrievedChunk(id=20, source_file="b.md", chunk_index=0, content="B0", fts_rank=2, fts_score=0.7),
        ]
        vec = [
            RetrievedChunk(id=30, source_file="c.md", chunk_index=0, content="C0", vector_rank=1, vector_score=0.95),
            RetrievedChunk(id=20, source_file="b.md", chunk_index=0, content="B0", vector_rank=2, vector_score=0.88),
        ]
        fused = reciprocal_rank_fusion(fts, vec, k=60)
        assert [c.id for c in fused] == [20, 10, 30]
        assert abs(fused[0].rrf_score - (1 / 62 + 1 / 62)) < 1e-9
        assert fused[0].fts_rank == 2
        assert fused[0].vector_rank == 2
        # Tie between id=10 (rank 1) and id=30 (rank 1) breaks deterministically by id
        assert fused[1].rrf_score == fused[2].rrf_score
        assert fused[1].id < fused[2].id

    def test_retrieve_validation_and_empty_queries(self) -> None:
        assert retrieve("   ") == []
        assert retrieve("return window", top_k=0) == []
        with pytest.raises(ValueError):
            retrieve("return window", mode="invalid_mode")  # type: ignore[arg-type]

    def test_fts_and_vector_search_with_mocked_session(self) -> None:
        row = MagicMock(
            id=5,
            source_file="return_policy.md",
            chunk_index=1,
            content="30 calendar days",
            chunk_metadata={"section": "Returns"},
            fts_score=0.75,
            distance=0.12,
        )
        session = MagicMock()
        session.execute.return_value.all.return_value = [row]

        fts_hits = fts_search("return window", top_k=5, session=session)
        assert len(fts_hits) == 1
        assert fts_hits[0].fts_rank == 1
        assert fts_hits[0].fts_score == 0.75

        vec_hits = vector_search([1.0, 0.0], top_k=5, session=session)
        assert len(vec_hits) == 1
        assert vec_hits[0].vector_rank == 1
        assert abs((vec_hits[0].vector_score or 0.0) - 0.88) < 1e-9

    def test_hybrid_retrieve_with_reranker(self, monkeypatch: pytest.MonkeyPatch) -> None:
        c1 = RetrievedChunk(id=1, source_file="a.md", chunk_index=0, content="First")
        c2 = RetrievedChunk(id=2, source_file="b.md", chunk_index=0, content="Second")

        monkeypatch.setattr("app.rag.retriever.fts_search", lambda q, top_k, session=None: [c1, c2])
        monkeypatch.setattr("app.rag.retriever.vector_search", lambda v, top_k, session=None: [c2])

        reranker = GeminiReranker(llm_provider=_FakeRerankLLM([1, 2]))
        hits = retrieve(
            "policy query",
            top_k=2,
            mode="hybrid",
            use_reranker=True,
            embedding_provider=_FakeEmbeddingProvider(),
            reranker=reranker,
        )
        assert [c.id for c in hits] == [1, 2]
        assert hits[0].rerank_score == 1.0


class TestGeminiReranker:
    def _sample_chunks(self) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(id=10, source_file="a.md", chunk_index=0, content="Chunk A", rrf_score=0.03),
            RetrievedChunk(id=20, source_file="b.md", chunk_index=0, content="Chunk B", rrf_score=0.02),
            RetrievedChunk(id=30, source_file="c.md", chunk_index=0, content="Chunk C", rrf_score=0.01),
        ]

    def test_reorders_candidates_and_backfills_if_partial(self) -> None:
        llm = _FakeRerankLLM([30, 10])
        reranker = GeminiReranker(llm_provider=llm)
        ranked = reranker.rerank("some query", self._sample_chunks(), top_k=3)
        assert [c.id for c in ranked] == [30, 10, 20]
        assert ranked[0].rerank_score == 1.0
        assert ranked[1].rerank_score == 0.5
        assert ranked[2].rerank_score is None

    @pytest.mark.parametrize(
        "bad_payload",
        [
            [999, 10],
            [True, 10],
            [],
            {"unexpected": [10]},
            "not-a-list",
            LLMError("429 quota exceeded"),
        ],
    )
    def test_falls_back_to_rrf_order_on_invalid_output_or_error(self, bad_payload: Any) -> None:
        llm = _FakeRerankLLM(bad_payload)
        reranker = GeminiReranker(llm_provider=llm)
        result = reranker.rerank("some query", self._sample_chunks(), top_k=2)
        assert [c.id for c in result] == [10, 20]
        assert all(c.rerank_score is None for c in result)

    def test_single_chunk_skips_llm_call(self) -> None:
        llm = _FakeRerankLLM([10])
        reranker = GeminiReranker(llm_provider=llm)
        result = reranker.rerank("query", self._sample_chunks()[:1], top_k=5)
        assert len(result) == 1
        assert llm.call_count == 0

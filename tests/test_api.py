"""FastAPI contract tests for health, documents, and SSE streaming /chat."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.agent.loop import AgentResult, SQLTraceItem
from app.api.routes_chat import get_agent_runner
from app.api.routes_docs import get_ingest_runner
from app.api.routes_health import get_health_checker
from app.db.session import get_rw_db
from app.llm.base import LLMConfigurationError, LLMRateLimitError
from app.main import create_app


def _parse_sse_frames(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse SSE text payload into ordered (event, json_data) pairs."""
    frames: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if event_name and data_lines:
            frames.append((event_name, json.loads("\n".join(data_lines))))
    return frames


class TestHealthEndpoint:
    def test_health_ok(self) -> None:
        app = create_app()
        app.dependency_overrides[get_health_checker] = lambda: (
            lambda: {"postgres": True, "pgvector": True, "readonly_role": True}
        )
        client = TestClient(app)

        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {
            "status": "ok",
            "api": True,
            "postgres": True,
            "pgvector": True,
            "readonly_role": True,
        }

    def test_health_degraded_returns_503(self) -> None:
        app = create_app()
        app.dependency_overrides[get_health_checker] = lambda: (
            lambda: {"postgres": True, "pgvector": False, "readonly_role": True}
        )
        client = TestClient(app)

        resp = client.get("/health")
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["pgvector"] is False


class TestDocumentsEndpoints:
    def test_list_documents(self) -> None:
        ts = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
        mock_rows = [
            SimpleNamespace(
                source_file="return_policy.md",
                chunk_count=3,
                total_tokens=1120,
                last_ingested_at=ts,
            ),
            SimpleNamespace(
                source_file="shipping_policy.md",
                chunk_count=2,
                total_tokens=840,
                last_ingested_at=ts,
            ),
        ]
        mock_db = MagicMock()
        mock_db.execute.return_value.all.return_value = mock_rows

        def override_db() -> Any:
            yield mock_db

        app = create_app()
        app.dependency_overrides[get_rw_db] = override_db
        client = TestClient(app)

        resp = client.get("/documents")
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_documents"] == 2
        assert body["total_chunks"] == 5
        assert body["documents"][0]["source_file"] == "return_policy.md"
        assert body["documents"][0]["chunk_count"] == 3

    def test_ingest_documents_success(self) -> None:
        app = create_app()
        app.dependency_overrides[get_ingest_runner] = lambda: (
            lambda: {
                "files_processed": 5,
                "chunks_stored": 11,
                "documents": [
                    {"source_file": "faq.md", "chunk_count": 2, "total_tokens": 710}
                ],
            }
        )
        client = TestClient(app)

        resp = client.post("/documents/ingest")
        assert resp.status_code == 200
        assert resp.json()["files_processed"] == 5
        assert resp.json()["chunks_stored"] == 11

    def test_ingest_documents_missing_api_key_returns_503(self) -> None:
        def failing_ingest() -> dict[str, Any]:
            raise LLMConfigurationError("GEMINI_API_KEY missing")

        app = create_app()
        app.dependency_overrides[get_ingest_runner] = lambda: failing_ingest
        client = TestClient(app)

        resp = client.post("/documents/ingest")
        assert resp.status_code == 503
        assert "not configured" in resp.json()["detail"].lower()


class TestChatSSEEndpoint:
    def test_chat_rejects_blank_message(self) -> None:
        app = create_app()
        client = TestClient(app)

        resp = client.post("/chat", json={"message": "   "})
        assert resp.status_code == 422

    def test_chat_streams_typed_sse_events_in_order(self) -> None:
        def fake_agent(
            user_message: str,
            *,
            history: Any = None,
            on_tool_event: Any = None,
            trace_id: str | None = None,
        ) -> AgentResult:
            if on_tool_event is not None:
                on_tool_event(
                    {
                        "step": 1,
                        "tool": "sql_query",
                        "status": "running",
                        "arguments": {"sql": "SELECT id, status FROM orders WHERE id = 1042"},
                        "latency_ms": 0.0,
                    }
                )
                on_tool_event(
                    {
                        "step": 1,
                        "tool": "sql_query",
                        "status": "success",
                        "arguments": {"sql": "SELECT id, status FROM orders WHERE id = 1042"},
                        "latency_ms": 8.4,
                    }
                )
            return AgentResult(
                answer="Order #1042 is currently delayed on express shipping.",
                trace_id=trace_id or "trace123",
                steps=2,
                tools_used=["sql_query"],
                sql_queries=[
                    SQLTraceItem(
                        sql="SELECT id, status FROM orders WHERE id = 1042 LIMIT 50",
                        columns=["id", "status"],
                        rows=[{"id": 1042, "status": "delayed"}],
                        row_count=1,
                        truncated=False,
                    )
                ],
                chunks=[],
                total_latency_ms=42.1,
            )

        app = create_app()
        app.dependency_overrides[get_agent_runner] = lambda: fake_agent
        client = TestClient(app)

        resp = client.post(
            "/chat",
            json={
                "message": "Check order #1042",
                "history": [{"role": "user", "content": "Hi"}],
            },
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers["cache-control"] == "no-cache"
        assert resp.headers["x-accel-buffering"] == "no"

        frames = _parse_sse_frames(resp.text)
        event_names = [name for name, _ in frames]
        assert event_names[:2] == ["tool_call", "tool_call"]
        assert "token" in event_names
        assert event_names[-2:] == ["sources", "done"]

        streamed_text = "".join(data["text"] for name, data in frames if name == "token")
        assert streamed_text == "Order #1042 is currently delayed on express shipping."

        sources_data = next(data for name, data in frames if name == "sources")
        assert sources_data["sql_queries"][0]["rows"] == [{"id": 1042, "status": "delayed"}]
        assert sources_data["total_latency_ms"] == 42.1

        done_data = next(data for name, data in frames if name == "done")
        assert done_data["steps"] == 2
        assert done_data["tools_used"] == ["sql_query"]

    def test_chat_sanitizes_internal_errors_and_dsns(self) -> None:
        def crashing_agent(*args: Any, **kwargs: Any) -> AgentResult:
            raise RuntimeError(
                "DB failed on postgresql+psycopg://askbiz:supersecret@localhost:5432/askbiz"
            )

        app = create_app()
        app.dependency_overrides[get_agent_runner] = lambda: crashing_agent
        client = TestClient(app)

        resp = client.post("/chat", json={"message": "Crash please"})
        assert resp.status_code == 200
        assert "supersecret" not in resp.text
        assert "postgresql" not in resp.text
        assert "Traceback" not in resp.text

        frames = _parse_sse_frames(resp.text)
        assert len(frames) == 1
        name, data = frames[0]
        assert name == "error"
        assert data["trace_id"]
        assert "internal error" in data["message"].lower()

    def test_chat_rate_limit_error_message(self) -> None:
        def rate_limited_agent(*args: Any, **kwargs: Any) -> AgentResult:
            raise LLMRateLimitError("429 quota exceeded")

        app = create_app()
        app.dependency_overrides[get_agent_runner] = lambda: rate_limited_agent
        client = TestClient(app)

        resp = client.post("/chat", json={"message": "Hi"})
        frames = _parse_sse_frames(resp.text)
        assert len(frames) == 1
        name, data = frames[0]
        assert name == "error"
        assert "rate-limited" in data["message"].lower()

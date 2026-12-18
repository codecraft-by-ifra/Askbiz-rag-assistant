"""Mocked unit tests for tool dispatching, tracing, SQL retries, and agent loop."""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest

from app.agent.loop import run_agent
from app.agent.prompts import ABSTENTION_PHRASE, build_system_prompt
from app.agent.tracer import LangfuseTracer, StructuredLogTracer, get_tracer
from app.config import Settings
from app.llm.base import LLMProvider, LLMResponse, Message, ToolCall, ToolDefinition
from app.tools.base import RegisteredTool, SEARCH_DOCUMENTS_TOOL, SQL_QUERY_TOOL, ToolRegistry


class ScriptedLLM(LLMProvider):
    """Deterministic LLM stub replaying scripted LLMResponses per turn."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        idx = len(self.calls)
        self.calls.append(
            {
                "messages": list(messages),
                "tool_names": [t.name for t in (tools or [])],
                "system_prompt": system_prompt,
            }
        )
        if idx >= len(self._responses):
            return LLMResponse(text="Default fallback")
        return self._responses[idx]

    def generate_json(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        response_schema: Any | None = None,
    ) -> Any:
        return {}


def _make_registry(sql_fn: Any = None, doc_fn: Any = None) -> ToolRegistry:
    return ToolRegistry(
        tools=[
            RegisteredTool(
                definition=SQL_QUERY_TOOL,
                required_arg="sql",
                handler=sql_fn
                or (
                    lambda sql: {
                        "sql": sql,
                        "columns": ["count"],
                        "rows": [{"count": 42}],
                        "row_count": 1,
                        "truncated": False,
                        "error": None,
                    }
                ),
            ),
            RegisteredTool(
                definition=SEARCH_DOCUMENTS_TOOL,
                required_arg="query",
                handler=doc_fn
                or (
                    lambda query: {
                        "query": query,
                        "chunks": [
                            {
                                "source_file": "return_policy.md",
                                "chunk_index": 0,
                                "content": "Returns accepted within 30 calendar days.",
                                "section": "1. Standard Return Window",
                                "score": 0.91,
                                "fts_rank": 1,
                                "fts_score": 0.85,
                                "vector_rank": 1,
                                "vector_score": 0.91,
                                "rrf_score": 0.032787,
                                "rerank_score": None,
                            }
                        ],
                        "chunk_count": 1,
                        "error": None,
                    }
                ),
            ),
        ]
    )


class TestAgentRoutingAndSynthesis:
    def test_sql_routing(self) -> None:
        llm = ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="sql_query",
                            arguments={"sql": "SELECT COUNT(*) AS count FROM orders LIMIT 50"},
                        )
                    ],
                    raw_payload={"opaque": "sig-1"},
                ),
                LLMResponse(text="There are 42 orders in total."),
            ]
        )
        result = run_agent(
            "How many orders do we have?",
            llm_provider=llm,
            tool_registry=_make_registry(),
            tracer=StructuredLogTracer(),
        )

        assert result.answer == "There are 42 orders in total."
        assert result.tools_used == ["sql_query"]
        assert result.steps == 2
        assert len(result.sql_queries) == 1
        assert result.sql_queries[0].rows == [{"count": 42}]
        assert result.chunks == []
        # Verify opaque provider_payload was preserved on assistant history turn
        assistant_msg = next(m for m in llm.calls[1]["messages"] if m.role == "assistant")
        assert assistant_msg.provider_payload == {"opaque": "sig-1"}

    def test_document_routing_and_chunks_capture(self) -> None:
        llm = ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="search_documents",
                            arguments={"query": "standard return window"},
                        )
                    ]
                ),
                LLMResponse(text="You can return items within 30 calendar days (return_policy.md)."),
            ]
        )
        result = run_agent(
            "What is the return window?",
            llm_provider=llm,
            tool_registry=_make_registry(),
            tracer=StructuredLogTracer(),
        )

        assert "30 calendar days" in result.answer
        assert result.tools_used == ["search_documents"]
        assert len(result.chunks) == 1
        assert result.chunks[0]["source_file"] == "return_policy.md"
        assert result.sql_queries == []

    def test_mixed_dual_tool_turn_and_live_callback_events(self) -> None:
        events: list[dict[str, Any]] = []

        def fake_sql(sql: str) -> dict[str, Any]:
            return {
                "sql": sql,
                "columns": ["id", "status", "shipping_method"],
                "rows": [{"id": 1042, "status": "delayed", "shipping_method": "express"}],
                "row_count": 1,
                "truncated": False,
                "error": None,
            }

        def fake_doc(query: str) -> dict[str, Any]:
            return {
                "query": query,
                "chunks": [
                    {
                        "source_file": "shipping_policy.md",
                        "chunk_index": 2,
                        "content": "Express delayed > 2 business days: 100% shipping fee refund.",
                        "section": "4. Delayed Delivery Compensation Policy",
                        "score": 0.94,
                        "fts_rank": 1,
                        "fts_score": 0.9,
                        "vector_rank": 1,
                        "vector_score": 0.94,
                        "rrf_score": 0.032787,
                        "rerank_score": None,
                    }
                ],
                "chunk_count": 1,
                "error": None,
            }

        llm = ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="c_sql",
                            name="sql_query",
                            arguments={"sql": "SELECT id, status, shipping_method FROM orders WHERE id = 1042"},
                        ),
                        ToolCall(
                            id="c_doc",
                            name="search_documents",
                            arguments={"query": "delayed express delivery shipping refund"},
                        ),
                    ]
                ),
                LLMResponse(
                    text="Order #1042 is delayed on express shipping; per shipping_policy.md you qualify for a 100% shipping fee refund."
                ),
            ]
        )

        result = run_agent(
            "My order #1042 is delayed, do I get a shipping refund?",
            llm_provider=llm,
            tool_registry=_make_registry(sql_fn=fake_sql, doc_fn=fake_doc),
            tracer=StructuredLogTracer(),
            on_tool_event=events.append,
        )

        assert result.tools_used == ["sql_query", "search_documents"]
        assert len(result.sql_queries) == 1
        assert len(result.chunks) == 1
        assert [e["status"] for e in events] == ["running", "success", "running", "success"]


class TestRetriesLimitsAndErrorHandling:
    def test_sql_one_retry_recovery(self) -> None:
        attempts: list[str] = []

        def flaky_sql(sql: str) -> dict[str, Any]:
            attempts.append(sql)
            if "bad_col" in sql:
                return {
                    "sql": sql,
                    "columns": [],
                    "rows": [],
                    "row_count": 0,
                    "truncated": False,
                    "error": "Column 'bad_col' is not allowed.",
                }
            return {
                "sql": sql,
                "columns": ["total"],
                "rows": [{"total": 1000}],
                "row_count": 1,
                "truncated": False,
                "error": None,
            }

        llm = ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[ToolCall(id="c1", name="sql_query", arguments={"sql": "SELECT bad_col FROM orders"})]
                ),
                LLMResponse(
                    tool_calls=[ToolCall(id="c2", name="sql_query", arguments={"sql": "SELECT COUNT(*) AS total FROM orders"})]
                ),
                LLMResponse(text="There are 1000 orders."),
            ]
        )

        result = run_agent(
            "Count all orders",
            llm_provider=llm,
            tool_registry=_make_registry(sql_fn=flaky_sql),
            tracer=StructuredLogTracer(),
            sql_retry_limit=1,
        )

        assert len(attempts) == 2
        assert result.answer == "There are 1000 orders."
        assert len(result.sql_queries) == 2
        assert result.sql_queries[0].error is not None
        assert result.sql_queries[1].error is None

    def test_sql_retry_exhausted_disables_sql_tool(self) -> None:
        def always_fail_sql(sql: str) -> dict[str, Any]:
            return {
                "sql": sql,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "truncated": False,
                "error": "Column 'bad' does not exist.",
            }

        llm = ScriptedLLM(
            [
                LLMResponse(tool_calls=[ToolCall(id="c1", name="sql_query", arguments={"sql": "SELECT bad FROM orders"})]),
                LLMResponse(tool_calls=[ToolCall(id="c2", name="sql_query", arguments={"sql": "SELECT bad2 FROM orders"})]),
                LLMResponse(text="I could not complete the database query due to invalid column errors."),
            ]
        )

        result = run_agent(
            "Broken query",
            llm_provider=llm,
            tool_registry=_make_registry(sql_fn=always_fail_sql),
            tracer=StructuredLogTracer(),
            sql_retry_limit=1,
        )

        # Turn 3 (index 2) must no longer offer sql_query after retry budget exhausted
        assert "sql_query" not in llm.calls[2]["tool_names"]
        assert "search_documents" in llm.calls[2]["tool_names"]
        assert "could not complete" in result.answer.lower()

    def test_max_steps_hard_cutoff(self) -> None:
        infinite_tool_responses = [
            LLMResponse(
                tool_calls=[
                    ToolCall(id=f"c{i}", name="search_documents", arguments={"query": f"q{i}"})
                ]
            )
            for i in range(10)
        ]
        llm = ScriptedLLM(infinite_tool_responses)

        result = run_agent(
            "Loop forever",
            llm_provider=llm,
            tool_registry=_make_registry(),
            tracer=StructuredLogTracer(),
            max_steps=3,
        )

        assert len(llm.calls) == 3
        assert result.steps == 3
        assert result.max_steps_reached is True
        assert "maximum number of reasoning steps" in result.answer.lower()

    def test_malformed_and_unknown_tool_arguments_do_not_crash(self) -> None:
        llm = ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(id="c1", name="nonexistent_tool", arguments={"x": 1}),
                        ToolCall(id="c2", name="search_documents", arguments={"wrong_key": "abc"}),
                        ToolCall(id="c3", name="sql_query", arguments={"sql": 12345}),  # type: ignore[dict-item]
                    ]
                ),
                LLMResponse(text="Recovered after malformed tool arguments."),
            ]
        )

        result = run_agent(
            "Test malformed tool calls",
            llm_provider=llm,
            tool_registry=_make_registry(),
            tracer=StructuredLogTracer(),
        )

        assert result.answer == "Recovered after malformed tool arguments."
        assert len(result.step_records) == 3
        assert all(rec.status == "error" for rec in result.step_records)

    def test_exact_abstention_response_when_no_policy_match(self) -> None:
        def empty_doc(query: str) -> dict[str, Any]:
            return {"query": query, "chunks": [], "chunk_count": 0, "error": None}

        llm = ScriptedLLM(
            [
                LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="search_documents",
                            arguments={"query": "cryptocurrency bitcoin payment refund"},
                        )
                    ]
                ),
                LLMResponse(text=ABSTENTION_PHRASE),
            ]
        )

        result = run_agent(
            "Can I pay with Dogecoin?",
            llm_provider=llm,
            tool_registry=_make_registry(doc_fn=empty_doc),
            tracer=StructuredLogTracer(),
        )

        assert result.answer == ABSTENTION_PHRASE
        assert ABSTENTION_PHRASE in build_system_prompt()


class TestTracers:
    def test_structured_log_tracer_emits_single_line_json(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        tracer = StructuredLogTracer()
        with caplog.at_level(logging.INFO, logger="askbiz.trace"):
            tracer.start_trace("trace123", "Hello")
            tracer.log_step(
                "trace123",
                1,
                "tool_call",
                tool_name="sql_query",
                arguments={"sql": "SELECT 1"},
                latency_ms=12.5,
                status="success",
            )
            tracer.end_trace("trace123", status="completed", total_latency_ms=20.0, steps=2, tools_used=["sql_query"])

        assert len(caplog.records) == 3
        for rec in caplog.records:
            assert "\n" not in rec.message
            parsed = json.loads(rec.message)
            assert parsed["trace_id"] == "trace123"

    def test_langfuse_stub_disabled_by_default(self) -> None:
        tracer = get_tracer(Settings(langfuse_enabled=False))
        assert isinstance(tracer, StructuredLogTracer)

        stub = LangfuseTracer(enabled=False)
        assert stub.enabled is False
        stub.start_trace("t1", "hi")
        stub.log_step("t1", 1, "tool_call")
        stub.end_trace("t1")

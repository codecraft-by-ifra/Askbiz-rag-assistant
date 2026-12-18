"""Tool-calling agent loop with step limits, SQL retry cap, and live event hooks."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, Field

from app.agent.prompts import build_system_prompt
from app.agent.tracer import Tracer, get_tracer
from app.config import get_settings
from app.llm.base import LLMProvider, Message
from app.llm.factory import get_llm_provider
from app.tools.base import ToolRegistry, build_default_tool_registry

ToolEventCallback = Callable[[dict[str, Any]], None]

_MAX_STEPS_FALLBACK_MESSAGE = (
    "I reached the maximum number of reasoning steps before completing a grounded answer. "
    "Please try rephrasing or narrowing your question."
)


class AgentStepRecord(BaseModel):
    """Structured audit record for a single tool execution inside an agent run."""

    step: int
    tool: str
    status: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0
    error: str | None = None


class SQLTraceItem(BaseModel):
    """Captured SQL execution record exposed to SSE sources and UI trace panel."""

    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    error: str | None = None


class AgentResult(BaseModel):
    """Final output and observability trace returned by run_agent."""

    answer: str
    trace_id: str
    steps: int
    tools_used: list[str] = Field(default_factory=list)
    sql_queries: list[SQLTraceItem] = Field(default_factory=list)
    chunks: list[dict[str, Any]] = Field(default_factory=list)
    step_records: list[AgentStepRecord] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    max_steps_reached: bool = False


def run_agent(
    user_message: str,
    *,
    history: Sequence[Message] | None = None,
    llm_provider: LLMProvider | None = None,
    tool_registry: ToolRegistry | None = None,
    tracer: Tracer | None = None,
    system_prompt: str | None = None,
    max_steps: int | None = None,
    sql_retry_limit: int | None = None,
    on_tool_event: ToolEventCallback | None = None,
    trace_id: str | None = None,
) -> AgentResult:
    """Execute the autonomous tool-calling loop with bounded steps and SQL retries."""
    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("user_message must be a non-empty string.")

    settings = get_settings()
    effective_max_steps = settings.agent_max_steps if max_steps is None else max_steps
    effective_sql_retry_limit = (
        settings.sql_retry_limit if sql_retry_limit is None else sql_retry_limit
    )
    if effective_max_steps < 1:
        raise ValueError("max_steps must be >= 1.")
    if effective_sql_retry_limit < 0:
        raise ValueError("sql_retry_limit must be >= 0.")

    active_llm = llm_provider or get_llm_provider(settings)
    active_registry = tool_registry or build_default_tool_registry()
    active_tracer = tracer or get_tracer(settings)
    active_system_prompt = system_prompt or build_system_prompt()
    active_trace_id = trace_id or uuid.uuid4().hex[:16]

    messages: list[Message] = list(history or [])
    messages.append(Message(role="user", content=user_message.strip()))

    tools_used: list[str] = []
    sql_queries: list[SQLTraceItem] = []
    chunks_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    step_records: list[AgentStepRecord] = []
    blocked_tools: set[str] = set()
    sql_error_count = 0
    steps_taken = 0

    t_start = time.perf_counter()
    active_tracer.start_trace(
        active_trace_id,
        user_message.strip(),
        metadata={"max_steps": effective_max_steps, "sql_retry_limit": effective_sql_retry_limit},
    )

    try:
        for step in range(1, effective_max_steps + 1):
            steps_taken = step
            available_tools = active_registry.definitions(exclude=blocked_tools)

            llm_t0 = time.perf_counter()
            response = active_llm.generate(
                messages=messages,
                tools=available_tools or None,
                system_prompt=active_system_prompt,
                temperature=0.0,
            )
            llm_latency_ms = round((time.perf_counter() - llm_t0) * 1000.0, 2)

            active_tracer.log_step(
                active_trace_id,
                step,
                "llm_call",
                latency_ms=llm_latency_ms,
                status="ok",
                metadata={
                    "requested_tools": [tc.name for tc in response.tool_calls],
                    "has_text": bool(response.text.strip()),
                },
            )

            if not response.tool_calls:
                answer = response.text.strip() or (
                    "I couldn't generate a response. Please try rephrasing your question."
                )
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                active_tracer.end_trace(
                    active_trace_id,
                    status="completed",
                    total_latency_ms=total_ms,
                    steps=steps_taken,
                    tools_used=tools_used,
                )
                return AgentResult(
                    answer=answer,
                    trace_id=active_trace_id,
                    steps=steps_taken,
                    tools_used=tools_used,
                    sql_queries=sql_queries,
                    chunks=list(chunks_by_key.values()),
                    step_records=step_records,
                    total_latency_ms=total_ms,
                    max_steps_reached=False,
                )

            messages.append(
                Message(
                    role="assistant",
                    content=response.text,
                    tool_calls=response.tool_calls,
                    provider_payload=response.raw_payload,
                )
            )

            for tc in response.tool_calls:
                safe_args = dict(tc.arguments) if isinstance(tc.arguments, dict) else {}
                if on_tool_event is not None:
                    on_tool_event(
                        {
                            "step": step,
                            "tool": tc.name,
                            "status": "running",
                            "arguments": safe_args,
                            "latency_ms": 0.0,
                        }
                    )

                tool_t0 = time.perf_counter()
                if tc.name in blocked_tools:
                    tool_result: dict[str, Any] = {
                        "error": (
                            f"Tool '{tc.name}' is disabled because the retry limit "
                            f"({effective_sql_retry_limit}) was exceeded."
                        ),
                        "retry_exhausted": True,
                    }
                else:
                    tool_result = active_registry.dispatch(tc.name, tc.arguments)
                tool_latency_ms = round((time.perf_counter() - tool_t0) * 1000.0, 2)

                tool_error = (
                    tool_result.get("error") if isinstance(tool_result, dict) else None
                )
                step_status = "error" if tool_error else "success"

                if tc.name in ("sql_query", "search_documents") and tc.name not in tools_used:
                    tools_used.append(tc.name)

                if tc.name == "sql_query":
                    sql_queries.append(
                        SQLTraceItem(
                            sql=str(tool_result.get("sql", safe_args.get("sql", ""))),
                            columns=list(tool_result.get("columns", [])),
                            rows=list(tool_result.get("rows", [])),
                            row_count=int(tool_result.get("row_count", 0)),
                            truncated=bool(tool_result.get("truncated", False)),
                            error=str(tool_error) if tool_error else None,
                        )
                    )
                    if tool_error:
                        sql_error_count += 1
                        if sql_error_count > effective_sql_retry_limit:
                            blocked_tools.add("sql_query")
                            tool_result = {
                                **tool_result,
                                "retry_exhausted": True,
                                "instruction": (
                                    "SQL retry limit reached. Do not call sql_query again; "
                                    "explain the failure honestly without fabricating numbers."
                                ),
                            }

                elif tc.name == "search_documents" and not tool_error:
                    for chunk in tool_result.get("chunks", []):
                        key = (
                            str(chunk.get("source_file", "")),
                            int(chunk.get("chunk_index", -1)),
                        )
                        existing = chunks_by_key.get(key)
                        if existing is None or float(chunk.get("score", 0.0)) > float(
                            existing.get("score", 0.0)
                        ):
                            chunks_by_key[key] = chunk

                step_records.append(
                    AgentStepRecord(
                        step=step,
                        tool=tc.name,
                        status=step_status,
                        arguments=safe_args,
                        latency_ms=tool_latency_ms,
                        error=str(tool_error) if tool_error else None,
                    )
                )

                active_tracer.log_step(
                    active_trace_id,
                    step,
                    "tool_call",
                    tool_name=tc.name,
                    arguments=safe_args,
                    latency_ms=tool_latency_ms,
                    status=step_status,
                    error=str(tool_error) if tool_error else None,
                )

                if on_tool_event is not None:
                    on_tool_event(
                        {
                            "step": step,
                            "tool": tc.name,
                            "status": step_status,
                            "arguments": safe_args,
                            "latency_ms": tool_latency_ms,
                        }
                    )

                messages.append(
                    Message(
                        role="tool",
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        tool_response=tool_result,
                        content=json.dumps(tool_result, default=str),
                    )
                )

        # Hard cap AGENT_MAX_STEPS reached without a final text turn
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        active_tracer.end_trace(
            active_trace_id,
            status="max_steps_reached",
            total_latency_ms=total_ms,
            steps=steps_taken,
            tools_used=tools_used,
        )
        return AgentResult(
            answer=_MAX_STEPS_FALLBACK_MESSAGE,
            trace_id=active_trace_id,
            steps=steps_taken,
            tools_used=tools_used,
            sql_queries=sql_queries,
            chunks=list(chunks_by_key.values()),
            step_records=step_records,
            total_latency_ms=total_ms,
            max_steps_reached=True,
        )
    except Exception as exc:
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        active_tracer.end_trace(
            active_trace_id,
            status="error",
            total_latency_ms=total_ms,
            steps=steps_taken,
            tools_used=tools_used,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise

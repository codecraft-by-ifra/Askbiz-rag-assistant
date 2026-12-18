"""Streamlit chat frontend for AskBiz consuming SSE from FastAPI."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

SAMPLE_PROMPTS: list[tuple[str, str]] = [
    ("SQL • Top Categories", "What are the top 5 product categories by total revenue?"),
    ("SQL • Last Month Orders", "How many orders were placed last month by status?"),
    (
        "Doc • Return & Restocking",
        "What is the return window and restocking fee for opened electronics?",
    ),
    (
        "Mixed • Delayed Order #1042",
        "What is the status of order #1042, and am I eligible for a shipping refund?",
    ),
    (
        "Abstain • Franchise Policy",
        "What is AskBiz's policy on retail franchise licensing fees and partner commission rates?",
    ),
]


def iter_sse_events(response: httpx.Response) -> Iterator[tuple[str, dict[str, Any]]]:
    """Parse an httpx streaming SSE response into (event_name, json_payload) pairs."""
    event_name = "message"
    data_lines: list[str] = []

    for raw_line in response.iter_lines():
        line = raw_line.rstrip("\r")
        if line == "":
            if data_lines:
                raw_json = "\n".join(data_lines)
                try:
                    yield event_name, json.loads(raw_json)
                except json.JSONDecodeError:
                    yield "error", {"message": "Received malformed stream payload from server."}
                event_name = "message"
                data_lines = []
            continue

        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip() or "message"
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].lstrip())

    if data_lines:
        raw_json = "\n".join(data_lines)
        try:
            yield event_name, json.loads(raw_json)
        except json.JSONDecodeError:
            yield "error", {"message": "Received malformed stream payload from server."}


def _fetch_health(base_url: str) -> dict[str, Any] | None:
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{base_url}/health")
            return resp.json()
    except Exception:
        return None


def _fetch_documents(base_url: str) -> dict[str, Any] | None:
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{base_url}/documents")
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        return None
    return None


def _trigger_ingest(base_url: str) -> tuple[bool, str]:
    try:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(f"{base_url}/documents/ingest")
            body = resp.json()
            if resp.status_code == 200:
                return (
                    True,
                    f"Ingested {body.get('files_processed', 0)} files "
                    f"({body.get('chunks_stored', 0)} chunks).",
                )
            detail = body.get("detail", f"HTTP {resp.status_code}")
            return False, f"Ingestion failed: {detail}"
    except Exception:
        return False, "Could not reach backend API for document ingestion."


def _format_chunk_badges(chunk: dict[str, Any]) -> str:
    parts: list[str] = []
    if chunk.get("rrf_score") is not None:
        parts.append(f"RRF: `{chunk['rrf_score']:.4f}`")
    if chunk.get("fts_rank") is not None:
        parts.append(f"FTS rank: `#{chunk['fts_rank']}`")
    if chunk.get("vector_rank") is not None:
        parts.append(f"Vector rank: `#{chunk['vector_rank']}`")
    if chunk.get("rerank_score") is not None:
        parts.append(f"Rerank: `{chunk['rerank_score']:.3f}`")
    return " · ".join(parts) if parts else f"Score: `{chunk.get('score', 0.0):.4f}`"


def _render_trace_panel(trace: dict[str, Any]) -> None:
    """Render the expandable 'How I got this answer' panel below an assistant reply."""
    with st.expander("How I got this answer", expanded=False):
        tools_used = trace.get("tools_used") or []
        steps = trace.get("steps", 0)
        latency_ms = float(trace.get("total_latency_ms", 0.0))
        trace_id = trace.get("trace_id", "-")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Tools Used", ", ".join(tools_used) if tools_used else "Direct")
        col2.metric("Agent Steps", steps)
        col3.metric("Total Latency", f"{latency_ms:.0f} ms")
        col4.markdown(f"**Trace ID**\n\n`{trace_id}`")

        tool_events = [
            ev
            for ev in (trace.get("tool_events") or [])
            if ev.get("status") in ("success", "error")
        ]
        if tool_events:
            st.markdown("**Tool Execution Log**")
            for ev in tool_events:
                icon = "✅" if ev.get("status") == "success" else "⚠️"
                st.caption(
                    f"{icon} Step {ev.get('step')} • `{ev.get('tool')}` • "
                    f"{float(ev.get('latency_ms', 0.0)):.1f} ms"
                )

        sql_queries = trace.get("sql_queries") or []
        if sql_queries:
            st.markdown("**SQL Queries Executed**")
            for idx, q in enumerate(sql_queries, start=1):
                if len(sql_queries) > 1:
                    st.caption(f"Query #{idx}")
                st.code(q.get("sql", ""), language="sql")
                if q.get("error"):
                    st.warning(f"SQL Error: {q['error']}")
                    continue

                row_count = int(q.get("row_count", 0))
                trunc_note = " (capped at 50 rows)" if q.get("truncated") else ""
                st.caption(f"Returned {row_count} row(s){trunc_note}")
                rows = q.get("rows") or []
                if rows:
                    st.dataframe(
                        pd.DataFrame(rows),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("Query returned 0 rows.")

        chunks = trace.get("chunks") or []
        if chunks:
            st.markdown("**Retrieved Policy Chunks**")
            for idx, chunk in enumerate(chunks, start=1):
                source = chunk.get("source_file", "unknown")
                chunk_idx = chunk.get("chunk_index", 0)
                section = chunk.get("section")
                title = f"{idx}. `{source}` (chunk #{chunk_idx})"
                if section:
                    title += f" — *{section}*"
                st.markdown(title)
                st.caption(_format_chunk_badges(chunk))
                st.code(chunk.get("content", ""), language="markdown")


def _render_sidebar(api_base_url: str) -> None:
    with st.sidebar:
        st.title("AskBiz Assistant")
        st.caption("Agentic PostgreSQL + Hybrid pgvector RAG")

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.rerun()

        st.divider()
        st.subheader("System Health")
        health = _fetch_health(api_base_url)
        if health is None:
            st.error(f"Backend unreachable at `{api_base_url}`")
        elif health.get("status") == "ok":
            st.success("API • PostgreSQL • pgvector • readonly OK")
        else:
            st.warning(
                "Degraded: "
                f"pg={health.get('postgres')}, "
                f"pgvector={health.get('pgvector')}, "
                f"readonly={health.get('readonly_role')}"
            )

        st.divider()
        st.subheader("Sample Prompts")
        for label, sample_text in SAMPLE_PROMPTS:
            if st.button(label, key=f"sample_{label}", use_container_width=True):
                st.session_state.pending_prompt = sample_text

        st.divider()
        st.subheader("Indexed Policy Docs")
        docs_data = _fetch_documents(api_base_url)
        if docs_data is None:
            st.caption("Document status unavailable.")
        elif not docs_data.get("documents"):
            st.info("No policy chunks indexed yet. Click below to ingest.")
        else:
            for doc in docs_data["documents"]:
                st.markdown(f"- `{doc['source_file']}` — **{doc['chunk_count']}** chunks")
            st.caption(
                f"Total: {docs_data.get('total_documents', 0)} docs, "
                f"{docs_data.get('total_chunks', 0)} chunks"
            )

        if st.button("Re-ingest Documents", use_container_width=True):
            with st.spinner("Chunking and embedding policy documents..."):
                ok, msg = _trigger_ingest(api_base_url)
            st.session_state.ingest_notice = (ok, msg)
            st.rerun()

        if st.session_state.get("ingest_notice"):
            notice_ok, notice_msg = st.session_state.pop("ingest_notice")
            if notice_ok:
                st.success(notice_msg)
            else:
                st.error(notice_msg)


def _stream_chat_turn(prompt: str, history: list[dict[str, str]], api_base_url: str) -> None:
    """Send prompt to POST /chat, stream SSE events live, and persist assistant turn."""
    with st.chat_message("assistant"):
        status_box = st.status("Thinking...", expanded=True)
        text_placeholder = st.empty()

        full_answer = ""
        tool_events: list[dict[str, Any]] = []
        trace_data: dict[str, Any] = {
            "trace_id": "",
            "tools_used": [],
            "steps": 0,
            "total_latency_ms": 0.0,
            "tool_events": tool_events,
            "sql_queries": [],
            "chunks": [],
        }
        error_message: str | None = None

        timeout = httpx.Timeout(connect=10.0, read=120.0, write=10.0, pool=10.0)
        try:
            with httpx.Client(timeout=timeout) as client:
                with client.stream(
                    "POST",
                    f"{api_base_url}/chat",
                    json={"message": prompt, "history": history},
                ) as response:
                    if response.status_code != 200:
                        error_message = (
                            f"Backend returned HTTP {response.status_code}. Please try again."
                        )
                    else:
                        for event_type, data in iter_sse_events(response):
                            if event_type == "tool_call":
                                tool_events.append(data)
                                tool_name = data.get("tool", "tool")
                                step_num = data.get("step", "?")
                                ev_status = data.get("status", "running")
                                latency_ms = float(data.get("latency_ms", 0.0))

                                if ev_status == "running":
                                    status_box.update(
                                        label=f"Running `{tool_name}` (step {step_num})...",
                                        state="running",
                                    )
                                    status_box.write(
                                        f"⏳ Step {step_num}: running `{tool_name}`..."
                                    )
                                elif ev_status == "success":
                                    status_box.write(
                                        f"✅ Step {step_num}: `{tool_name}` finished in "
                                        f"{latency_ms:.1f} ms"
                                    )
                                else:
                                    status_box.write(
                                        f"⚠️ Step {step_num}: `{tool_name}` returned an error "
                                        f"({latency_ms:.1f} ms)"
                                    )

                            elif event_type == "token":
                                full_answer += str(data.get("text", ""))
                                text_placeholder.markdown(full_answer + "▌")

                            elif event_type == "sources":
                                trace_data["trace_id"] = data.get("trace_id", "")
                                trace_data["sql_queries"] = data.get("sql_queries", [])
                                trace_data["chunks"] = data.get("chunks", [])
                                trace_data["total_latency_ms"] = float(
                                    data.get("total_latency_ms", 0.0)
                                )

                            elif event_type == "done":
                                trace_data["trace_id"] = data.get(
                                    "trace_id", trace_data["trace_id"]
                                )
                                trace_data["steps"] = int(data.get("steps", 0))
                                trace_data["tools_used"] = data.get("tools_used", [])

                            elif event_type == "error":
                                error_message = str(
                                    data.get("message", "An unexpected error occurred.")
                                )
                                trace_data["trace_id"] = data.get("trace_id", "")
                                break
        except httpx.ConnectError:
            error_message = (
                "Cannot connect to the AskBiz API backend. Ensure FastAPI is running."
            )
        except httpx.TimeoutException:
            error_message = "The request timed out while waiting for the assistant response."
        except Exception:
            error_message = "An unexpected communication error occurred."

        if error_message is not None:
            status_box.update(label="Request failed", state="error", expanded=False)
            text_placeholder.error(error_message)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": f"⚠️ {error_message}",
                    "trace": None,
                    "is_error": True,
                }
            )
            return

        total_ms = float(trace_data.get("total_latency_ms", 0.0))
        steps_count = int(trace_data.get("steps", 0))
        status_box.update(
            label=f"Completed in {steps_count} step(s) ({total_ms:.0f} ms)",
            state="complete",
            expanded=False,
        )
        text_placeholder.markdown(full_answer)
        _render_trace_panel(trace_data)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": full_answer,
                "trace": trace_data,
            }
        )


def main() -> None:
    """Render the AskBiz Streamlit chat application."""
    st.set_page_config(
        page_title="AskBiz Assistant",
        page_icon="🛍️",
        layout="wide",
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    _render_sidebar(API_BASE_URL)

    st.header("AskBiz Store Assistant")
    st.caption(
        "Ask about store orders, revenue, inventory, shipping, returns, warranty, or privacy policies."
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("trace"):
                _render_trace_panel(msg["trace"])

    chat_input_prompt = st.chat_input(
        "Ask about orders, revenue, shipping, returns, or store policies..."
    )
    queued_prompt = st.session_state.pop("pending_prompt", None)
    prompt = chat_input_prompt or queued_prompt

    if prompt and prompt.strip():
        clean_prompt = prompt.strip()
        history_payload = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
            if m.get("content") and not m.get("is_error")
        ]
        st.session_state.messages.append({"role": "user", "content": clean_prompt, "trace": None})
        with st.chat_message("user"):
            st.markdown(clean_prompt)
        _stream_chat_turn(clean_prompt, history_payload, API_BASE_URL)


if __name__ == "__main__":
    main()

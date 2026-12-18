"""Streaming chat endpoint emitting typed Server-Sent Events (SSE)."""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.agent.loop import AgentResult, run_agent
from app.api.schemas import ChatRequest, format_sse
from app.llm.base import LLMConfigurationError, LLMRateLimitError, LLMTransientError, Message

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

AgentRunner = Callable[..., AgentResult]
_WORD_PIECE_RE = re.compile(r"\S+\s*|\s+")


def get_agent_runner() -> AgentRunner:
    """Dependency provider for executing the tool-calling agent loop."""
    return run_agent


def _chunk_answer_tokens(text: str, words_per_chunk: int = 2) -> list[str]:
    """Split an answer into whitespace-preserving token pieces for SSE streaming."""
    if not text:
        return []
    pieces = _WORD_PIECE_RE.findall(text)
    if not pieces:
        return [text]
    return [
        "".join(pieces[i : i + words_per_chunk])
        for i in range(0, len(pieces), words_per_chunk)
    ]


def _sanitize_chat_error(exc: BaseException) -> str:
    """Map internal exceptions to safe user-facing messages with zero secret/DSN leakage."""
    if isinstance(exc, LLMConfigurationError):
        return "LLM provider is not configured. Please verify your API key and settings."
    if isinstance(exc, LLMRateLimitError):
        return "The AI service is temporarily rate-limited. Please wait a moment and try again."
    if isinstance(exc, LLMTransientError):
        return "The AI service is temporarily unavailable. Please try again shortly."
    return "An internal error occurred while processing your request. Please try again."


@router.post("/chat")
async def chat_endpoint(
    payload: ChatRequest,
    agent_runner: AgentRunner = Depends(get_agent_runner),
) -> StreamingResponse:
    """Stream agent tool calls, answer tokens, sources, and completion over SSE."""
    trace_id = uuid.uuid4().hex[:16]
    history_messages = [
        Message(role=item.role, content=item.content) for item in payload.history
    ]

    async def event_stream() -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def _push_threadsafe(kind: str, data: Any) -> None:
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, (kind, data))

        def _on_tool_event(event_data: dict[str, Any]) -> None:
            _push_threadsafe("tool_call", event_data)

        def _worker() -> None:
            try:
                result = agent_runner(
                    payload.message,
                    history=history_messages,
                    on_tool_event=_on_tool_event,
                    trace_id=trace_id,
                )
                _push_threadsafe("result", result)
            except Exception as exc:
                logger.exception(
                    "Agent execution failed trace_id=%s error_type=%s",
                    trace_id,
                    type(exc).__name__,
                )
                _push_threadsafe("error", exc)

        worker_task = asyncio.create_task(asyncio.to_thread(_worker))
        try:
            while True:
                kind, data = await queue.get()
                if kind == "tool_call":
                    yield format_sse("tool_call", data)
                    continue

                if kind == "result":
                    result: AgentResult = data
                    for piece in _chunk_answer_tokens(result.answer):
                        yield format_sse("token", {"text": piece})
                        await asyncio.sleep(0)

                    yield format_sse(
                        "sources",
                        {
                            "trace_id": result.trace_id,
                            "sql_queries": [q.model_dump() for q in result.sql_queries],
                            "chunks": result.chunks,
                            "total_latency_ms": result.total_latency_ms,
                        },
                    )
                    yield format_sse(
                        "done",
                        {
                            "trace_id": result.trace_id,
                            "steps": result.steps,
                            "tools_used": result.tools_used,
                        },
                    )
                    break

                if kind == "error":
                    yield format_sse(
                        "error",
                        {
                            "message": _sanitize_chat_error(data),
                            "trace_id": trace_id,
                        },
                    )
                    break
        finally:
            if not worker_task.done():
                await asyncio.gather(worker_task, return_exceptions=True)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

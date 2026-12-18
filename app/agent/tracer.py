"""Agent tracing interfaces: Structured JSON logging and optional Langfuse hook."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from app.config import Settings, get_settings

trace_logger = logging.getLogger("askbiz.trace")
_module_logger = logging.getLogger(__name__)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Tracer(ABC):
    """Abstract observability tracer for agent turns, tool calls, and completions."""

    @abstractmethod
    def start_trace(
        self,
        trace_id: str,
        user_message: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Record the beginning of an agent request trace."""

    @abstractmethod
    def log_step(
        self,
        trace_id: str,
        step: int,
        event_type: str,
        *,
        tool_name: str | None = None,
        arguments: dict[str, Any] | None = None,
        latency_ms: float = 0.0,
        status: str = "ok",
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Record a single LLM or tool execution step inside a trace."""

    @abstractmethod
    def end_trace(
        self,
        trace_id: str,
        *,
        status: str = "completed",
        total_latency_ms: float = 0.0,
        steps: int = 0,
        tools_used: Sequence[str] | None = None,
        error: str | None = None,
    ) -> None:
        """Record the completion of an agent request trace."""


class StructuredLogTracer(Tracer):
    """Emits single-line JSON trace records to the askbiz.trace logger."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or trace_logger

    def _emit(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, default=str, ensure_ascii=False)
        self._logger.info(line)

    def start_trace(
        self,
        trace_id: str,
        user_message: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._emit(
            {
                "timestamp": _utc_iso(),
                "event": "trace_start",
                "trace_id": trace_id,
                "user_message": user_message,
                "metadata": metadata or {},
            }
        )

    def log_step(
        self,
        trace_id: str,
        step: int,
        event_type: str,
        *,
        tool_name: str | None = None,
        arguments: dict[str, Any] | None = None,
        latency_ms: float = 0.0,
        status: str = "ok",
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._emit(
            {
                "timestamp": _utc_iso(),
                "event": "trace_step",
                "trace_id": trace_id,
                "step": step,
                "event_type": event_type,
                "tool_name": tool_name,
                "arguments": arguments,
                "latency_ms": round(float(latency_ms), 2),
                "status": status,
                "error": error,
                "metadata": metadata or {},
            }
        )

    def end_trace(
        self,
        trace_id: str,
        *,
        status: str = "completed",
        total_latency_ms: float = 0.0,
        steps: int = 0,
        tools_used: Sequence[str] | None = None,
        error: str | None = None,
    ) -> None:
        self._emit(
            {
                "timestamp": _utc_iso(),
                "event": "trace_end",
                "trace_id": trace_id,
                "status": status,
                "total_latency_ms": round(float(total_latency_ms), 2),
                "steps": steps,
                "tools_used": list(tools_used or []),
                "error": error,
            }
        )


class LangfuseTracer(Tracer):
    """Optional Langfuse tracer behind LANGFUSE_ENABLED=false with graceful degradation."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        public_key: str = "",
        secret_key: str = "",
        host: str = "https://cloud.langfuse.com",
        client: Any | None = None,
    ) -> None:
        self._enabled = bool(enabled)
        self._client: Any | None = client
        self._active_traces: dict[str, Any] = {}

        if not self._enabled:
            return

        if self._client is None:
            if not public_key.strip() or not secret_key.strip():
                _module_logger.warning(
                    "LANGFUSE_ENABLED=true but LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY is empty; "
                    "degrading LangfuseTracer to no-op."
                )
                self._enabled = False
                return

            try:
                from langfuse import Langfuse  # type: ignore[import-not-found]

                self._client = Langfuse(
                    public_key=public_key.strip(),
                    secret_key=secret_key.strip(),
                    host=host.strip(),
                )
            except ImportError:
                _module_logger.warning(
                    "LANGFUSE_ENABLED=true but 'langfuse' package is not installed "
                    "(install with `pip install -e .[observability]`); degrading to no-op."
                )
                self._enabled = False
            except Exception as exc:
                _module_logger.warning(
                    "Failed to initialize Langfuse client (%s: %s); degrading to no-op.",
                    type(exc).__name__,
                    exc,
                )
                self._enabled = False

    @property
    def enabled(self) -> bool:
        """Return whether Langfuse tracing is active."""
        return self._enabled

    def start_trace(
        self,
        trace_id: str,
        user_message: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not self._enabled or self._client is None:
            return
        try:
            if hasattr(self._client, "trace"):
                self._active_traces[trace_id] = self._client.trace(
                    id=trace_id,
                    name="askbiz_agent",
                    input={"message": user_message},
                    metadata=metadata or {},
                )
            elif hasattr(self._client, "start_span"):
                self._active_traces[trace_id] = self._client.start_span(
                    name="askbiz_agent",
                    input={"message": user_message},
                    metadata={"trace_id": trace_id, **(metadata or {})},
                )
        except Exception as exc:
            _module_logger.warning("Langfuse start_trace failed (%s): %s", type(exc).__name__, exc)

    def log_step(
        self,
        trace_id: str,
        step: int,
        event_type: str,
        *,
        tool_name: str | None = None,
        arguments: dict[str, Any] | None = None,
        latency_ms: float = 0.0,
        status: str = "ok",
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not self._enabled or self._client is None:
            return
        trace_handle = self._active_traces.get(trace_id)
        if trace_handle is None:
            return
        try:
            span_name = f"step_{step}_{tool_name or event_type}"
            payload_meta = {
                "step": step,
                "event_type": event_type,
                "tool_name": tool_name,
                "latency_ms": round(float(latency_ms), 2),
                "status": status,
                "error": error,
                **(metadata or {}),
            }
            if hasattr(trace_handle, "span"):
                trace_handle.span(
                    name=span_name,
                    input=arguments or {},
                    metadata=payload_meta,
                )
            elif hasattr(trace_handle, "start_span"):
                child = trace_handle.start_span(
                    name=span_name,
                    input=arguments or {},
                    metadata=payload_meta,
                )
                if hasattr(child, "end"):
                    child.end()
        except Exception as exc:
            _module_logger.warning("Langfuse log_step failed (%s): %s", type(exc).__name__, exc)

    def end_trace(
        self,
        trace_id: str,
        *,
        status: str = "completed",
        total_latency_ms: float = 0.0,
        steps: int = 0,
        tools_used: Sequence[str] | None = None,
        error: str | None = None,
    ) -> None:
        if not self._enabled or self._client is None:
            return
        trace_handle = self._active_traces.pop(trace_id, None)
        try:
            if trace_handle is not None:
                output_meta = {
                    "status": status,
                    "total_latency_ms": round(float(total_latency_ms), 2),
                    "steps": steps,
                    "tools_used": list(tools_used or []),
                    "error": error,
                }
                if hasattr(trace_handle, "update"):
                    trace_handle.update(output=output_meta)
                if hasattr(trace_handle, "end"):
                    trace_handle.end()
            if hasattr(self._client, "flush"):
                self._client.flush()
        except Exception as exc:
            _module_logger.warning("Langfuse end_trace failed (%s): %s", type(exc).__name__, exc)


class CompositeTracer(Tracer):
    """Fan-out tracer forwarding events to multiple Tracer backends."""

    def __init__(self, tracers: Sequence[Tracer]) -> None:
        self._tracers = list(tracers)

    def start_trace(
        self,
        trace_id: str,
        user_message: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        for tracer in self._tracers:
            tracer.start_trace(trace_id, user_message, metadata=metadata)

    def log_step(
        self,
        trace_id: str,
        step: int,
        event_type: str,
        *,
        tool_name: str | None = None,
        arguments: dict[str, Any] | None = None,
        latency_ms: float = 0.0,
        status: str = "ok",
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        for tracer in self._tracers:
            tracer.log_step(
                trace_id,
                step,
                event_type,
                tool_name=tool_name,
                arguments=arguments,
                latency_ms=latency_ms,
                status=status,
                error=error,
                metadata=metadata,
            )

    def end_trace(
        self,
        trace_id: str,
        *,
        status: str = "completed",
        total_latency_ms: float = 0.0,
        steps: int = 0,
        tools_used: Sequence[str] | None = None,
        error: str | None = None,
    ) -> None:
        for tracer in self._tracers:
            tracer.end_trace(
                trace_id,
                status=status,
                total_latency_ms=total_latency_ms,
                steps=steps,
                tools_used=tools_used,
                error=error,
            )


def get_tracer(settings: Settings | None = None) -> Tracer:
    """Return the active Tracer based on LANGFUSE_ENABLED configuration."""
    cfg = settings or get_settings()
    structured = StructuredLogTracer()
    if not cfg.langfuse_enabled:
        return structured

    langfuse = LangfuseTracer(
        enabled=cfg.langfuse_enabled,
        public_key=cfg.langfuse_public_key,
        secret_key=cfg.langfuse_secret_key,
        host=cfg.langfuse_host,
    )
    if not langfuse.enabled:
        return structured
    return CompositeTracer([structured, langfuse])

"""Structured single-line JSON logging configuration for AskBiz."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

from app.config import get_settings

_EXTRA_KEYS = (
    "trace_id",
    "operation",
    "attempt",
    "max_retries",
    "delay_ms",
    "error_type",
    "status_code",
)


class JsonLogFormatter(logging.Formatter):
    """Formats application logs as single-line JSON while passing through JSON trace lines."""

    def format(self, record: logging.LogRecord) -> str:
        # StructuredLogTracer already emits single-line JSON on askbiz.trace
        if record.name == "askbiz.trace":
            return record.getMessage()

        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in _EXTRA_KEYS:
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(level: str | None = None) -> None:
    """Configure root stdout logging with single-line JSON formatting."""
    settings = get_settings()
    target_level = (level or settings.log_level or "INFO").upper()

    root_logger = logging.getLogger()
    root_logger.setLevel(target_level)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonLogFormatter())

    root_logger.handlers.clear()
    root_logger.addHandler(handler)

"""Safe read-only SQL execution tool backed by AST validation and askbiz_readonly."""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.session import ro_session
from app.safety.sql_validator import SQLValidationError, validate_sql

logger = logging.getLogger(__name__)

_DSN_RE = re.compile(r"[a-zA-Z0-9+.-]+://[^\s'\"`]+")


def _serialize_value(value: Any) -> Any:
    """Convert PostgreSQL/Python scalar and container values into JSON-safe primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, list):
        return [_serialize_value(item) for item in value]
    if isinstance(value, tuple):
        return [_serialize_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _serialize_value(v) for k, v in value.items()}
    return str(value)


def _sanitize_db_error(exc: BaseException) -> str:
    """Extract a concise, safe error message without leaking DSNs or stack traces."""
    raw_source = getattr(exc, "orig", None) or exc
    raw_msg = str(raw_source)
    lowered = raw_msg.lower()

    if "statement timeout" in lowered or "querycanceled" in lowered:
        return (
            "Query timed out after exceeding the database statement timeout. "
            "Please simplify joins or narrow your filters."
        )
    if "permission denied" in lowered or "insufficientprivilege" in lowered:
        return "Permission denied: the read-only role can only SELECT from the 6 business tables."
    if "read-only transaction" in lowered or "readonlysqltransaction" in lowered:
        return "Write operations are blocked on the read-only database connection."

    # Keep only the primary Postgres error line and strip any DSN/URL credentials
    first_line = raw_msg.splitlines()[0].strip() if raw_msg else type(exc).__name__
    cleaned = _DSN_RE.sub("[REDACTED_DSN]", first_line)
    if len(cleaned) > 240:
        cleaned = cleaned[:237] + "..."
    return f"SQL execution error: {cleaned}"


def sql_query(
    sql: str,
    *,
    max_limit: int | None = None,
    session: Session | None = None,
) -> dict[str, Any]:
    """Validate SQL via AST and execute against the restricted askbiz_readonly role."""
    try:
        validated = validate_sql(sql, max_limit=max_limit)
    except SQLValidationError as exc:
        logger.warning("SQL validation rejected query: %s", exc)
        return {
            "sql": sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "error": str(exc),
        }

    def _run(db: Session) -> dict[str, Any]:
        result = db.execute(text(validated.sql))
        columns = [str(col) for col in result.keys()]
        raw_rows = result.fetchall()
        rows = [
            {col: _serialize_value(val) for col, val in zip(columns, row, strict=True)}
            for row in raw_rows
        ]
        truncated = validated.limit_was_capped or (
            not validated.had_explicit_limit and len(rows) >= validated.effective_limit
        )
        return {
            "sql": validated.sql,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
            "error": None,
        }

    try:
        if session is not None:
            return _run(session)
        with ro_session() as managed_session:
            return _run(managed_session)
    except SQLAlchemyError as exc:
        sanitized = _sanitize_db_error(exc)
        logger.warning("SQL execution failed: %s", sanitized)
        return {
            "sql": validated.sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "error": sanitized,
        }
    except Exception as exc:
        sanitized = _sanitize_db_error(exc)
        logger.warning("Unexpected SQL tool error: %s", type(exc).__name__)
        return {
            "sql": validated.sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "error": sanitized,
        }

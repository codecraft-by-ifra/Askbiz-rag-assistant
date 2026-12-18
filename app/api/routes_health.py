"""Health check endpoint verifying API, PostgreSQL, pgvector, and readonly role."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse

from app.api.schemas import HealthResponse
from app.db.session import check_db_health

router = APIRouter(tags=["health"])

HealthChecker = Callable[[], dict[str, bool]]


def get_health_checker() -> HealthChecker:
    """Dependency provider for database health verification."""
    return check_db_health


@router.get("/health", response_model=HealthResponse)
def health_check(
    health_checker: HealthChecker = Depends(get_health_checker),
) -> JSONResponse:
    """Verify API liveness, PostgreSQL connectivity, pgvector extension, and readonly role."""
    checks = health_checker()
    postgres_ok = bool(checks.get("postgres", False))
    pgvector_ok = bool(checks.get("pgvector", False))
    readonly_ok = bool(checks.get("readonly_role", False))

    healthy = postgres_ok and pgvector_ok and readonly_ok
    payload = HealthResponse(
        status="ok" if healthy else "degraded",
        api=True,
        postgres=postgres_ok,
        pgvector=pgvector_ok,
        readonly_role=readonly_ok,
    )
    return JSONResponse(
        status_code=status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload.model_dump(),
    )

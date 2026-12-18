"""Database engine, session management, and schema initialization helpers."""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings

DEFAULT_SCHEMA_PATH = Path(__file__).with_name("schema.sql")


@lru_cache(maxsize=1)
def get_rw_engine() -> Engine:
    """Return the cached read-write SQLAlchemy engine for ingestion and seeding."""
    settings = get_settings()
    return create_engine(
        settings.database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
    )


@lru_cache(maxsize=1)
def get_ro_engine() -> Engine:
    """Return the cached restricted read-only SQLAlchemy engine for sql_query."""
    settings = get_settings()
    return create_engine(
        settings.readonly_database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
    )


@lru_cache(maxsize=1)
def get_rw_session_factory() -> sessionmaker[Session]:
    """Return the cached read-write sessionmaker."""
    return sessionmaker(
        bind=get_rw_engine(),
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )


@lru_cache(maxsize=1)
def get_ro_session_factory() -> sessionmaker[Session]:
    """Return the cached read-only sessionmaker."""
    return sessionmaker(
        bind=get_ro_engine(),
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )


def reset_engines() -> None:
    """Dispose cached engines and clear session factories (useful in tests)."""
    for cache_fn in (
        get_rw_session_factory,
        get_ro_session_factory,
    ):
        cache_fn.cache_clear()

    for engine_fn in (get_rw_engine, get_ro_engine):
        if engine_fn.cache_info().currsize > 0:
            engine_fn().dispose()
        engine_fn.cache_clear()


@contextmanager
def rw_session() -> Iterator[Session]:
    """Provide a transactional read-write session scope."""
    session = get_rw_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def ro_session() -> Iterator[Session]:
    """Provide a read-only session with transaction-local statement timeout."""
    settings = get_settings()
    session = get_ro_session_factory()()
    try:
        timeout_ms = f"{int(settings.sql_statement_timeout_ms)}ms"
        session.execute(
            text("SELECT set_config('statement_timeout', :timeout_ms, true)"),
            {"timeout_ms": timeout_ms},
        )
        yield session
    finally:
        # Always roll back on exit; read-only queries never persist changes.
        session.rollback()
        session.close()


def get_rw_db() -> Iterator[Session]:
    """FastAPI dependency yielding a read-write database session."""
    with rw_session() as session:
        yield session


def get_ro_db() -> Iterator[Session]:
    """FastAPI dependency yielding a restricted read-only database session."""
    with ro_session() as session:
        yield session


def init_db(schema_path: Path | None = None) -> None:
    """Apply schema.sql idempotently and sync role password and vector dimension."""
    settings = get_settings()
    path = schema_path or DEFAULT_SCHEMA_PATH
    sql_script = path.read_text(encoding="utf-8")

    if settings.embedding_dim != 768:
        sql_script = sql_script.replace(
            "VECTOR(768)",
            f"VECTOR({int(settings.embedding_dim)})",
        )

    readonly_pw = settings.effective_readonly_password

    with get_rw_engine().begin() as conn:
        conn.execute(
            text("SELECT set_config('askbiz.readonly_password', :pw, true)"),
            {"pw": readonly_pw},
        )
        # Execute via DBAPI cursor without parameters so psycopg uses simple query
        # protocol for multi-statement DDL and DO $$ blocks.
        with conn.connection.cursor() as cur:
            cur.execute(sql_script)


def check_db_health() -> dict[str, bool]:
    """Verify PostgreSQL connectivity, pgvector extension, and readonly role access."""
    pg_ok = False
    pgvector_ok = False
    ro_ok = False

    try:
        with get_rw_engine().connect() as conn:
            pg_ok = conn.execute(text("SELECT 1")).scalar_one() == 1
            pgvector_ok = bool(
                conn.execute(
                    text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
                ).scalar_one()
            )
    except Exception:
        pg_ok = False
        pgvector_ok = False

    try:
        with get_ro_engine().connect() as conn:
            ro_ok = conn.execute(text("SELECT 1")).scalar_one() == 1
    except Exception:
        ro_ok = False

    return {
        "postgres": pg_ok,
        "pgvector": pgvector_ok,
        "readonly_role": ro_ok,
    }


if __name__ == "__main__":
    init_db()
    print("Database schema initialized successfully.")

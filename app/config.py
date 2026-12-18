"""Application configuration powered by pydantic-settings."""

from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url


class Settings(BaseSettings):
    """Centralized runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_env: str = Field(default="dev", description="Runtime environment (dev, test, prod).")
    log_level: str = Field(default="INFO", description="Structured log level.")
    api_base_url: str = Field(
        default="http://localhost:8000",
        description="Backend base URL consumed by the Streamlit frontend.",
    )

    # PostgreSQL / pgvector
    postgres_user: str = Field(default="askbiz")
    postgres_password: str = Field(default="askbiz_dev_password")
    postgres_db: str = Field(default="askbiz")
    postgres_port: int = Field(default=5432, ge=1, le=65535)

    readonly_db_user: str = Field(default="askbiz_readonly")
    readonly_db_password: str = Field(default="askbiz_readonly_dev_password")

    database_url: str = Field(
        default="postgresql+psycopg://askbiz:askbiz_dev_password@localhost:5432/askbiz",
        description="Read-write DSN used for migrations, seeding, and document ingestion.",
    )
    readonly_database_url: str = Field(
        default=(
            "postgresql+psycopg://askbiz_readonly:"
            "askbiz_readonly_dev_password@localhost:5432/askbiz"
        ),
        description="Restricted read-only DSN used exclusively by the sql_query tool.",
    )

    # LLM & Embedding Providers
    llm_provider: str = Field(default="gemini")
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-3.5-flash-lite")

    embedding_provider: str = Field(default="gemini")
    gemini_embedding_model: str = Field(default="gemini-embedding-001")
    embedding_dim: int = Field(
        default=768,
        ge=1,
        le=2000,
        description="Embedding vector dimension; capped at 2000 for pgvector HNSW.",
    )

    # Retry & Rate-Limit Backoff
    gemini_max_retries: int = Field(default=4, ge=0, le=10)
    gemini_retry_base_seconds: float = Field(default=1.0, gt=0.0)
    gemini_retry_max_seconds: float = Field(default=16.0, gt=0.0)

    # Agent & SQL Safety
    agent_max_steps: int = Field(default=5, ge=1, le=20)
    sql_retry_limit: int = Field(default=1, ge=0, le=5)
    sql_max_limit: int = Field(default=50, ge=1, le=500)
    sql_statement_timeout_ms: int = Field(default=5000, ge=100, le=60000)

    # RAG & Reranker
    rag_chunk_size_tokens: int = Field(default=500, ge=50, le=4000)
    rag_chunk_overlap_tokens: int = Field(default=80, ge=0, le=1000)
    rag_rrf_candidate_k: int = Field(default=10, ge=1, le=50)
    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_use_reranker: bool = Field(default=False)

    # Synthetic Data & Evaluation
    faker_seed: int = Field(default=42)
    eval_use_llm_judge: bool = Field(default=False)

    # Tracing / Langfuse (disabled stub until Step 11)
    langfuse_enabled: bool = Field(default=False)
    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")
    langfuse_host: str = Field(default="https://cloud.langfuse.com")

    @model_validator(mode="after")
    def _validate_cross_field_bounds(self) -> "Settings":
        if self.rag_chunk_overlap_tokens >= self.rag_chunk_size_tokens:
            raise ValueError(
                "rag_chunk_overlap_tokens must be strictly smaller than rag_chunk_size_tokens."
            )
        if self.gemini_retry_max_seconds < self.gemini_retry_base_seconds:
            raise ValueError(
                "gemini_retry_max_seconds must be >= gemini_retry_base_seconds."
            )
        if self.rag_top_k > self.rag_rrf_candidate_k:
            raise ValueError("rag_top_k must be <= rag_rrf_candidate_k.")
        return self

    @property
    def effective_readonly_password(self) -> str:
        """Resolve the password for askbiz_readonly from DSN or fallback env var."""
        try:
            parsed = make_url(self.readonly_database_url)
            if parsed.password:
                return parsed.password
        except Exception:
            pass
        return self.readonly_db_password


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()

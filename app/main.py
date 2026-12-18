"""FastAPI application entrypoint for AskBiz."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes_chat import router as chat_router
from app.api.routes_docs import router as docs_router
from app.api.routes_health import router as health_router
from app.logging import configure_logging


def create_app() -> FastAPI:
    """Construct and configure the AskBiz FastAPI application."""
    configure_logging()

    application = FastAPI(
        title="AskBiz Agentic RAG API",
        version="0.1.0",
        description=(
            "Autonomous PostgreSQL + Hybrid pgvector RAG assistant for the fictional AskBiz store."
        ),
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:8501",
            "http://127.0.0.1:8501",
            "http://frontend:8501",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health_router)
    application.include_router(docs_router)
    application.include_router(chat_router)

    return application


app = create_app()

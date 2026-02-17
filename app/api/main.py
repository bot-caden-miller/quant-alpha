"""FastAPI application entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import advice, backtests, models, portfolio
from app.models.database import create_db_and_tables


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Run startup and shutdown logic."""
    # Startup: initialise database tables
    create_db_and_tables()
    yield
    # Shutdown: nothing to clean up for SQLite


def create_app() -> FastAPI:
    """Build and configure the FastAPI application.

    Returns:
        Configured FastAPI instance.
    """
    app = FastAPI(
        title="quant-alpha API",
        description="AI-powered stock research, backtesting, and paper trading system.",
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS — allow all origins in development; tighten in production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Routers
    app.include_router(portfolio.router, prefix="/portfolio", tags=["portfolio"])
    app.include_router(models.router, prefix="/models", tags=["models"])
    app.include_router(backtests.router, prefix="/backtests", tags=["backtests"])
    app.include_router(advice.router, prefix="/advice", tags=["advice"])

    @app.get("/health", tags=["system"])
    async def health() -> dict[str, str]:
        """Health check endpoint."""
        return {"status": "ok", "version": "0.1.0"}

    return app


app = create_app()

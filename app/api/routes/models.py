"""Investment model API routes."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel
from sqlmodel import select

from app.config.settings import get_settings
from app.core.orchestrator import Orchestrator
from app.models.database import InvestmentModel, ModelBacktest, get_session

logger = logging.getLogger(__name__)
router = APIRouter()

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class CreateModelRequest(BaseModel):
    """Request to create a new investment model."""

    name: str
    temperature: float
    tickers: list[str]
    lookback_days: int = 365


class BacktestSummary(BaseModel):
    """Minimal backtest result for embedding in model responses."""

    id: Optional[int]
    start_date: str
    end_date: str
    total_return: float
    sharpe: float
    max_drawdown: float
    volatility: float
    created_at: datetime


class ModelOut(BaseModel):
    """Response schema for a single investment model."""

    id: Optional[int]
    name: str
    temperature: float
    parameters: dict
    created_at: datetime
    performance_summary: dict
    backtests: list[BacktestSummary] = []


class ModelListItem(BaseModel):
    """Condensed model info for list responses."""

    id: Optional[int]
    name: str
    temperature: float
    created_at: datetime
    performance_summary: dict


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/create", status_code=status.HTTP_201_CREATED)
async def create_model(request: CreateModelRequest) -> dict:
    """Create and store a new investment model.

    Args:
        request: Model creation parameters.

    Returns:
        Dict with the new model's id.
    """
    orchestrator = Orchestrator(get_settings())
    try:
        model = orchestrator.create_model(
            name=request.name,
            temperature=request.temperature,
            tickers=request.tickers,
            lookback_days=request.lookback_days,
        )
        return {"model_id": model.id, "name": model.name}
    except Exception as exc:
        logger.error("Model creation failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/", response_model=list[ModelListItem])
async def list_models() -> list[ModelListItem]:
    """Return all stored investment models.

    Returns:
        List of ModelListItem objects.
    """
    with get_session() as session:
        models = session.exec(select(InvestmentModel)).all()
        return [
            ModelListItem(
                id=m.id,
                name=m.name,
                temperature=m.temperature,
                created_at=m.created_at,
                performance_summary=m.get_performance_summary(),
            )
            for m in models
        ]


@router.get("/compare")
async def compare_models(
    model_ids: str = Query(..., description="Comma-separated model IDs, e.g. 1,2,3"),
) -> dict:
    """Compare multiple models side by side.

    Args:
        model_ids: Comma-separated string of model primary keys.

    Returns:
        Dict mapping model name -> performance summary.
    """
    try:
        ids = [int(x.strip()) for x in model_ids.split(",") if x.strip()]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid model_ids format.") from exc

    result: dict[str, dict] = {}
    with get_session() as session:
        for model_id in ids:
            model = session.get(InvestmentModel, model_id)
            if model is None:
                result[str(model_id)] = {"error": "Not found"}
                continue
            backtests = session.exec(
                select(ModelBacktest).where(ModelBacktest.model_id == model_id)
            ).all()
            latest_bt = sorted(backtests, key=lambda b: b.created_at)[-1] if backtests else None
            result[model.name] = {
                "id": model.id,
                "temperature": model.temperature,
                "performance_summary": model.get_performance_summary(),
                "latest_backtest": {
                    "total_return": latest_bt.total_return,
                    "sharpe": latest_bt.sharpe,
                    "max_drawdown": latest_bt.max_drawdown,
                    "volatility": latest_bt.volatility,
                    "start_date": str(latest_bt.start_date),
                    "end_date": str(latest_bt.end_date),
                }
                if latest_bt
                else None,
            }
    return result


@router.get("/{model_id}", response_model=ModelOut)
async def get_model(model_id: int) -> ModelOut:
    """Return a single model with all its backtests.

    Args:
        model_id: Model primary key.

    Returns:
        ModelOut with full detail.
    """
    with get_session() as session:
        model = session.get(InvestmentModel, model_id)
        if model is None:
            raise HTTPException(status_code=404, detail="Model not found.")

        backtests = session.exec(
            select(ModelBacktest).where(ModelBacktest.model_id == model_id)
        ).all()

        bt_summaries = [
            BacktestSummary(
                id=bt.id,
                start_date=str(bt.start_date),
                end_date=str(bt.end_date),
                total_return=bt.total_return,
                sharpe=bt.sharpe,
                max_drawdown=bt.max_drawdown,
                volatility=bt.volatility,
                created_at=bt.created_at,
            )
            for bt in backtests
        ]

        return ModelOut(
            id=model.id,
            name=model.name,
            temperature=model.temperature,
            parameters=model.get_parameters(),
            created_at=model.created_at,
            performance_summary=model.get_performance_summary(),
            backtests=bt_summaries,
        )

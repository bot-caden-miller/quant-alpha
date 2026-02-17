"""Backtest API routes."""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from sqlmodel import select

from app.config.settings import get_settings
from app.core.orchestrator import Orchestrator
from app.models.database import ModelBacktest, get_session

logger = logging.getLogger(__name__)
router = APIRouter()

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class RunBacktestRequest(BaseModel):
    """Request body for running a backtest."""

    model_id: int
    start_date: date
    end_date: date
    initial_capital: float = 100_000.0


class BacktestOut(BaseModel):
    """Full backtest result schema."""

    id: Optional[int]
    model_id: int
    start_date: date
    end_date: date
    total_return: float
    sharpe: float
    max_drawdown: float
    volatility: float
    equity_curve: list[float]
    created_at: datetime


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/run", status_code=status.HTTP_201_CREATED)
async def run_backtest(request: RunBacktestRequest) -> dict:
    """Run a backtest for a stored model and persist the result.

    Args:
        request: Backtest parameters.

    Returns:
        Dict with the new backtest's id and summary metrics.
    """
    orchestrator = Orchestrator(get_settings())
    try:
        bt = orchestrator.run_backtest(
            model_id=request.model_id,
            start_date=request.start_date,
            end_date=request.end_date,
            initial_capital=request.initial_capital,
        )
        return {
            "backtest_id": bt.id,
            "total_return": bt.total_return,
            "sharpe": bt.sharpe,
            "max_drawdown": bt.max_drawdown,
            "volatility": bt.volatility,
        }
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Backtest failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/model/{model_id}", response_model=list[BacktestOut])
async def get_model_backtests(model_id: int) -> list[BacktestOut]:
    """Return all backtests for a given model.

    Args:
        model_id: Model primary key.

    Returns:
        List of BacktestOut objects sorted by created_at descending.
    """
    with get_session() as session:
        backtests = session.exec(
            select(ModelBacktest).where(ModelBacktest.model_id == model_id)
        ).all()
        return [
            BacktestOut(
                id=bt.id,
                model_id=bt.model_id,
                start_date=bt.start_date,
                end_date=bt.end_date,
                total_return=bt.total_return,
                sharpe=bt.sharpe,
                max_drawdown=bt.max_drawdown,
                volatility=bt.volatility,
                equity_curve=bt.get_equity_curve(),
                created_at=bt.created_at,
            )
            for bt in sorted(backtests, key=lambda b: b.created_at, reverse=True)
        ]


@router.get("/{backtest_id}", response_model=BacktestOut)
async def get_backtest(backtest_id: int) -> BacktestOut:
    """Return a single backtest result.

    Args:
        backtest_id: Backtest primary key.

    Returns:
        BacktestOut with full equity curve.
    """
    with get_session() as session:
        bt = session.get(ModelBacktest, backtest_id)
        if bt is None:
            raise HTTPException(status_code=404, detail="Backtest not found.")
        return BacktestOut(
            id=bt.id,
            model_id=bt.model_id,
            start_date=bt.start_date,
            end_date=bt.end_date,
            total_return=bt.total_return,
            sharpe=bt.sharpe,
            max_drawdown=bt.max_drawdown,
            volatility=bt.volatility,
            equity_curve=bt.get_equity_curve(),
            created_at=bt.created_at,
        )

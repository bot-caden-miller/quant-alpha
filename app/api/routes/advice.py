"""Advice generation API routes."""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.config.settings import get_settings
from app.core.orchestrator import Orchestrator

logger = logging.getLogger(__name__)
router = APIRouter()

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class GenerateAdviceRequest(BaseModel):
    """Request body for generating investment advice."""

    temperature: float = Field(..., ge=0.0, le=1.0, description="Risk tolerance scalar.")
    tickers: list[str] = Field(..., min_length=1, description="Candidate ticker symbols.")
    user_portfolio_id: Optional[int] = Field(
        default=None, description="Optional user portfolio to compare against."
    )


class ComparisonInfo(BaseModel):
    """Comparison metrics embedded in the advice response."""

    ai_outperformance: bool
    expected_return_diff: float
    volatility_diff: float


class AdviceOut(BaseModel):
    """Structured investment advice output."""

    model_name: str
    temperature: float
    suggested_allocation: dict[str, float]
    risk_profile: str
    market_regime: str
    confidence_score: float
    comparison_to_user: dict[str, Any]
    warnings: list[str]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/generate", response_model=AdviceOut, status_code=status.HTTP_200_OK)
async def generate_advice(request: GenerateAdviceRequest) -> AdviceOut:
    """Generate structured investment advice.

    Runs the temperature model builder on the provided tickers and
    optionally compares the AI allocation to the user's portfolio.

    Args:
        request: Advice generation parameters.

    Returns:
        AdviceOut with allocation, risk profile, regime, and comparison.
    """
    orchestrator = Orchestrator(get_settings())
    try:
        advice = orchestrator.generate_advice(
            temperature=request.temperature,
            tickers=[t.upper() for t in request.tickers],
            user_portfolio_id=request.user_portfolio_id,
        )
        return AdviceOut(**advice)
    except Exception as exc:
        logger.error("Advice generation failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

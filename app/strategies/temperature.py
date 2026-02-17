"""Temperature-based investment model strategy.

Temperature is a scalar [0.0, 1.0] that controls how aggressive the model is.
Low temperature → conservative, high temperature → speculative.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Sector universe for each risk tier
_LOW_SECTORS = [
    "Technology",
    "Healthcare",
    "Financials",
    "Consumer Staples",
    "Utilities",
    "Industrials",
    "Real Estate",
    "Energy",
    "Materials",
    "Communication Services",
    "Consumer Discretionary",
]
_MED_SECTORS = _LOW_SECTORS  # all sectors allowed at medium
_HIGH_SECTORS = _LOW_SECTORS


@dataclass
class ModelParameters:
    """Parameters that define a temperature-calibrated investment model.

    Attributes:
        temperature: Scalar [0.0, 1.0] representing risk tolerance.
        sharpe_threshold: Minimum acceptable Sharpe ratio for inclusion.
        momentum_window: Lookback window (days) for momentum calculation.
        volatility_cap: Maximum annualised volatility allowed per position.
        min_market_cap_b: Minimum market cap in billions.
        max_position_size: Maximum single-position weight (0–1).
        rebalance_freq: How often to rebalance ('daily', 'weekly', 'monthly').
        allowed_sectors: Sectors permitted in the portfolio.
        require_trend_confirmation: Whether to require a price above MA200.
        description: Human-readable description of the risk profile.
    """

    temperature: float
    sharpe_threshold: float
    momentum_window: int
    volatility_cap: float
    min_market_cap_b: float
    max_position_size: float
    rebalance_freq: str
    allowed_sectors: list[str]
    require_trend_confirmation: bool
    description: str

    def to_dict(self) -> dict[str, Any]:
        """Serialise parameters to a plain dict."""
        return {
            "temperature": self.temperature,
            "sharpe_threshold": self.sharpe_threshold,
            "momentum_window": self.momentum_window,
            "volatility_cap": self.volatility_cap,
            "min_market_cap_b": self.min_market_cap_b,
            "max_position_size": self.max_position_size,
            "rebalance_freq": self.rebalance_freq,
            "allowed_sectors": self.allowed_sectors,
            "require_trend_confirmation": self.require_trend_confirmation,
            "description": self.description,
        }


def _lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation between a and b at factor t ∈ [0, 1]."""
    return a + (b - a) * t


def get_parameters_for_temperature(temp: float) -> ModelParameters:
    """Interpolate ModelParameters from a temperature scalar.

    Three anchor tiers:
    - LOW  (temp = 0.0): conservative, large-cap, trend-following
    - MED  (temp = 0.5): balanced growth
    - HIGH (temp = 1.0): speculative, small-cap, momentum-driven

    Args:
        temp: Temperature value in [0.0, 1.0].

    Returns:
        Interpolated ModelParameters instance.
    """
    temp = float(np.clip(temp, 0.0, 1.0))

    # Anchor definitions
    low = dict(
        sharpe_threshold=1.5,
        momentum_window=60,
        volatility_cap=0.15,
        min_market_cap_b=50.0,
        max_position_size=0.10,
        rebalance_freq="monthly",
        require_trend_confirmation=True,
        description="Conservative — large-cap quality stocks with strong risk-adjusted returns.",
    )
    med = dict(
        sharpe_threshold=0.8,
        momentum_window=30,
        volatility_cap=0.25,
        min_market_cap_b=5.0,
        max_position_size=0.15,
        rebalance_freq="weekly",
        require_trend_confirmation=False,
        description="Balanced growth — diversified across sectors with moderate risk tolerance.",
    )
    high = dict(
        sharpe_threshold=0.3,
        momentum_window=14,
        volatility_cap=0.45,
        min_market_cap_b=0.5,
        max_position_size=0.20,
        rebalance_freq="daily",
        require_trend_confirmation=False,
        description="Speculative — small-cap momentum stocks with high volatility tolerance.",
    )

    if temp <= 0.5:
        # Interpolate between low and med
        t = temp / 0.5
        anchor_a, anchor_b = low, med
    else:
        # Interpolate between med and high
        t = (temp - 0.5) / 0.5
        anchor_a, anchor_b = med, high

    sharpe_threshold = _lerp(anchor_a["sharpe_threshold"], anchor_b["sharpe_threshold"], t)
    momentum_window = int(round(_lerp(anchor_a["momentum_window"], anchor_b["momentum_window"], t)))
    volatility_cap = _lerp(anchor_a["volatility_cap"], anchor_b["volatility_cap"], t)
    min_market_cap_b = _lerp(anchor_a["min_market_cap_b"], anchor_b["min_market_cap_b"], t)
    max_position_size = _lerp(anchor_a["max_position_size"], anchor_b["max_position_size"], t)

    # Rebalance freq: pick from anchor_b once past midpoint of the band
    rebalance_freq = anchor_b["rebalance_freq"] if t > 0.5 else anchor_a["rebalance_freq"]
    require_trend = anchor_a["require_trend_confirmation"] if t < 0.5 else anchor_b["require_trend_confirmation"]
    description = anchor_b["description"] if t > 0.5 else anchor_a["description"]

    return ModelParameters(
        temperature=temp,
        sharpe_threshold=round(sharpe_threshold, 4),
        momentum_window=momentum_window,
        volatility_cap=round(volatility_cap, 4),
        min_market_cap_b=round(min_market_cap_b, 4),
        max_position_size=round(max_position_size, 4),
        rebalance_freq=rebalance_freq,
        allowed_sectors=_LOW_SECTORS,  # all sectors at all temperatures
        require_trend_confirmation=require_trend,
        description=description,
    )


class TemperatureModelBuilder:
    """Builds a portfolio allocation from a list of tickers and a temperature value.

    The builder:
    1. Derives ModelParameters from the temperature.
    2. Scores each ticker by momentum and volatility.
    3. Filters out candidates that don't meet the parameter thresholds.
    4. Normalises the surviving scores into portfolio weights.
    """

    def build(
        self,
        tickers: list[str],
        temperature: float,
        price_data: dict[str, pd.DataFrame],
    ) -> dict[str, float]:
        """Build a weight allocation for the supplied tickers.

        Args:
            tickers: Candidate ticker symbols.
            temperature: Risk tolerance scalar [0.0, 1.0].
            price_data: Dict of ticker -> OHLCV DataFrame (must contain 'close').

        Returns:
            Dict of {ticker: weight} where weights sum to 1.0.
            Returns equal weights for all tickers if scoring fails.
        """
        params = get_parameters_for_temperature(temperature)
        scores: dict[str, float] = {}

        for ticker in tickers:
            df = price_data.get(ticker)
            if df is None or df.empty or "close" not in df.columns:
                logger.warning("No price data for %s; skipping.", ticker)
                continue

            closes = df["close"].dropna()
            if len(closes) < params.momentum_window:
                logger.warning(
                    "Insufficient data for %s (%d bars < %d window); skipping.",
                    ticker,
                    len(closes),
                    params.momentum_window,
                )
                continue

            # --- Momentum score: percentage return over window ---
            momentum = (closes.iloc[-1] / closes.iloc[-params.momentum_window] - 1.0)

            # --- Volatility: annualised daily std dev ---
            daily_returns = closes.pct_change().dropna()
            ann_vol = float(daily_returns.std() * np.sqrt(252))

            # --- Filter by volatility cap ---
            if ann_vol > params.volatility_cap:
                logger.debug(
                    "%s excluded: vol %.3f > cap %.3f", ticker, ann_vol, params.volatility_cap
                )
                continue

            # --- Simple Sharpe proxy: momentum / volatility ---
            if ann_vol == 0:
                continue
            sharpe_proxy = momentum / ann_vol

            if sharpe_proxy < params.sharpe_threshold:
                logger.debug(
                    "%s excluded: sharpe %.3f < threshold %.3f",
                    ticker,
                    sharpe_proxy,
                    params.sharpe_threshold,
                )
                continue

            scores[ticker] = max(sharpe_proxy, 0.0)

        if not scores:
            logger.warning(
                "No tickers survived filtering at temp=%.2f; returning equal weights.", temperature
            )
            equal = 1.0 / len(tickers) if tickers else 0.0
            return {t: equal for t in tickers}

        # Normalise scores to weights
        total_score = sum(scores.values())
        raw_weights = {t: s / total_score for t, s in scores.items()}

        # Cap individual positions
        weights = _apply_position_cap(raw_weights, params.max_position_size)
        return weights


def _apply_position_cap(
    weights: dict[str, float], cap: float, max_iters: int = 50
) -> dict[str, float]:
    """Iteratively redistribute weight from capped positions to uncapped ones.

    Args:
        weights: Initial weight dict (sums to 1.0).
        cap: Maximum allowed weight per ticker.
        max_iters: Maximum redistribution iterations.

    Returns:
        Adjusted weight dict summing to 1.0.
    """
    w = dict(weights)
    for _ in range(max_iters):
        capped = {t: cap for t, v in w.items() if v > cap}
        if not capped:
            break
        excess = sum(v - cap for v in w.values() if v > cap)
        free = {t: v for t, v in w.items() if v <= cap}
        total_free = sum(free.values()) or 1e-9
        w = {t: cap for t in capped}
        for t, v in free.items():
            w[t] = v + excess * (v / total_free)

    # Final normalise
    total = sum(w.values()) or 1.0
    return {t: v / total for t, v in w.items()}

"""Portfolio comparison engine — user portfolio vs. AI model."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

import pandas as pd

from app.portfolio.construction import PortfolioConstructor

if TYPE_CHECKING:
    from app.models.database import UserPosition

logger = logging.getLogger(__name__)


@dataclass
class ComparisonResult:
    """Side-by-side performance comparison of user and AI portfolios.

    Attributes:
        total_return_user: User portfolio total return.
        total_return_ai: AI portfolio total return.
        sharpe_user: User portfolio annualised Sharpe ratio.
        sharpe_ai: AI portfolio annualised Sharpe ratio.
        max_drawdown_user: User portfolio max drawdown (negative).
        max_drawdown_ai: AI portfolio max drawdown (negative).
        volatility_user: User portfolio annualised volatility.
        volatility_ai: AI portfolio annualised volatility.
        overlap_pct: Fraction of tickers shared between portfolios.
        sector_allocation_user: Sector weights for the user portfolio.
        sector_allocation_ai: Sector weights for the AI portfolio.
        outperformance: AI total return minus user total return.
        equity_curve_user: User portfolio equity time series.
        equity_curve_ai: AI portfolio equity time series.
        position_table: DataFrame listing both portfolios' positions.
    """

    total_return_user: float
    total_return_ai: float
    sharpe_user: float
    sharpe_ai: float
    max_drawdown_user: float
    max_drawdown_ai: float
    volatility_user: float
    volatility_ai: float
    overlap_pct: float
    sector_allocation_user: dict[str, float]
    sector_allocation_ai: dict[str, float]
    outperformance: float
    equity_curve_user: pd.Series
    equity_curve_ai: pd.Series
    position_table: pd.DataFrame


class ComparisonEngine:
    """Compares a user's portfolio against an AI-generated allocation."""

    def compare(
        self,
        user_positions: list["UserPosition"],
        ai_weights: dict[str, float],
        price_data: dict[str, pd.DataFrame],
        start_date: date,
        end_date: date,
        initial_capital: float = 100_000.0,
    ) -> ComparisonResult:
        """Run the comparison.

        Args:
            user_positions: List of UserPosition ORM objects.
            ai_weights: Target weights for the AI model {ticker: weight}.
            price_data: Dict of ticker -> OHLCV DataFrame with 'close'.
            start_date: Comparison start date.
            end_date: Comparison end date.
            initial_capital: Starting capital for equity curve simulation.

        Returns:
            ComparisonResult with all metrics populated.
        """
        constructor = PortfolioConstructor()

        # --- Build user weights from positions ---
        user_weights = self._positions_to_weights(user_positions)

        # --- Equity curves ---
        eq_user = self._build_curve(user_weights, price_data, start_date, end_date, initial_capital)
        eq_ai = self._build_curve(ai_weights, price_data, start_date, end_date, initial_capital)

        # --- Performance metrics ---
        perf_user = constructor.calculate_performance(eq_user)
        perf_ai = constructor.calculate_performance(eq_ai)

        # --- Ticker overlap ---
        user_tickers = set(user_weights.keys())
        ai_tickers = set(ai_weights.keys())
        total_unique = len(user_tickers | ai_tickers)
        overlap_pct = len(user_tickers & ai_tickers) / total_unique if total_unique > 0 else 0.0

        # --- Sector allocation ---
        sector_user = self._get_sector_allocation(user_positions, user_weights)
        sector_ai = self._get_sector_allocation_from_weights(ai_weights, price_data)

        # --- Position table ---
        position_table = self._build_position_table(user_weights, ai_weights)

        return ComparisonResult(
            total_return_user=perf_user["total_return"],
            total_return_ai=perf_ai["total_return"],
            sharpe_user=perf_user["sharpe"],
            sharpe_ai=perf_ai["sharpe"],
            max_drawdown_user=perf_user["max_drawdown"],
            max_drawdown_ai=perf_ai["max_drawdown"],
            volatility_user=perf_user["volatility"],
            volatility_ai=perf_ai["volatility"],
            overlap_pct=round(overlap_pct, 4),
            sector_allocation_user=sector_user,
            sector_allocation_ai=sector_ai,
            outperformance=round(perf_ai["total_return"] - perf_user["total_return"], 6),
            equity_curve_user=eq_user,
            equity_curve_ai=eq_ai,
            position_table=position_table,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _positions_to_weights(
        positions: list["UserPosition"],
    ) -> dict[str, float]:
        """Convert UserPosition list to a weight dict based on market value.

        Uses quantity * avg_price as a proxy for market value when live
        prices are unavailable.

        Args:
            positions: List of UserPosition objects.

        Returns:
            Dict of {ticker: weight}.
        """
        if not positions:
            return {}
        market_values: dict[str, float] = {}
        for pos in positions:
            mv = float(pos.quantity) * float(pos.avg_price)
            market_values[pos.ticker] = market_values.get(pos.ticker, 0.0) + mv

        total = sum(market_values.values()) or 1.0
        return {t: v / total for t, v in market_values.items()}

    @staticmethod
    def _build_curve(
        weights: dict[str, float],
        price_data: dict[str, pd.DataFrame],
        start_date: date,
        end_date: date,
        initial_capital: float,
    ) -> pd.Series:
        """Build an equity curve filtered to the comparison date range."""
        if not weights:
            return pd.Series([initial_capital], name="portfolio_value")

        try:
            # Filter price data to date range
            filtered: dict[str, pd.DataFrame] = {}
            for ticker, df in price_data.items():
                if df.empty:
                    continue
                idx = pd.to_datetime(df.index).tz_localize(None)
                df2 = df.copy()
                df2.index = idx
                df2 = df2[
                    (df2.index >= pd.Timestamp(start_date))
                    & (df2.index <= pd.Timestamp(end_date))
                ]
                if not df2.empty:
                    filtered[ticker] = df2

            return PortfolioConstructor.build_equity_curve(weights, filtered, initial_capital)
        except Exception as exc:
            logger.warning("Equity curve build failed: %s", exc)
            return pd.Series([initial_capital], name="portfolio_value")

    @staticmethod
    def _get_sector_allocation(
        positions: list["UserPosition"],
        weights: dict[str, float],
    ) -> dict[str, float]:
        """Compute sector weights from user positions.

        Args:
            positions: List of UserPosition objects (may have sector field).
            weights: Weight per ticker.

        Returns:
            Dict of {sector: combined_weight}.
        """
        sector_weights: dict[str, float] = {}
        for pos in positions:
            sector = pos.sector or "Unknown"
            w = weights.get(pos.ticker, 0.0)
            sector_weights[sector] = sector_weights.get(sector, 0.0) + w

        # Normalise
        total = sum(sector_weights.values()) or 1.0
        return {s: round(v / total, 4) for s, v in sector_weights.items()}

    @staticmethod
    def _get_sector_allocation_from_weights(
        ai_weights: dict[str, float],
        price_data: dict[str, pd.DataFrame],
    ) -> dict[str, float]:
        """Placeholder sector allocation for AI portfolio.

        Without live sector lookups here, all weight goes to 'Mixed'.
        The data provider's get_sector() should be called upstream to
        enrich the weights dict with sector info if needed.

        Args:
            ai_weights: AI portfolio weights.
            price_data: Unused here; kept for future enrichment.

        Returns:
            Dict of {sector: weight}.
        """
        # In a full implementation, we'd look up sectors from provider
        return {"Mixed": 1.0}

    @staticmethod
    def _build_position_table(
        user_weights: dict[str, float],
        ai_weights: dict[str, float],
    ) -> pd.DataFrame:
        """Build a side-by-side position weight comparison table.

        Args:
            user_weights: User portfolio weights.
            ai_weights: AI portfolio weights.

        Returns:
            DataFrame with columns [ticker, user_weight, ai_weight, diff].
        """
        all_tickers = sorted(set(user_weights) | set(ai_weights))
        rows = []
        for ticker in all_tickers:
            uw = user_weights.get(ticker, 0.0)
            aw = ai_weights.get(ticker, 0.0)
            rows.append(
                {
                    "ticker": ticker,
                    "user_weight": round(uw, 4),
                    "ai_weight": round(aw, 4),
                    "diff": round(aw - uw, 4),
                }
            )
        return pd.DataFrame(rows)

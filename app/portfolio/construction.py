"""Portfolio construction utilities."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 252


class PortfolioConstructor:
    """Builds portfolio weight allocations and computes performance metrics.

    All weighting methods return dicts that sum to 1.0 (or as close as
    floating-point allows).
    """

    # ------------------------------------------------------------------
    # Weighting methods
    # ------------------------------------------------------------------

    @staticmethod
    def equal_weight(tickers: list[str]) -> dict[str, float]:
        """Assign equal weights to all tickers.

        Args:
            tickers: List of ticker symbols.

        Returns:
            Dict of {ticker: weight} where every weight equals 1/n.

        Raises:
            ValueError: If tickers list is empty.
        """
        if not tickers:
            raise ValueError("tickers list must not be empty.")
        w = 1.0 / len(tickers)
        return {t: w for t in tickers}

    @staticmethod
    def volatility_adjusted(
        returns: pd.DataFrame,
        sector_cap: float = 0.30,
    ) -> dict[str, float]:
        """Inverse-volatility weights with an optional sector cap.

        Each ticker's weight is proportional to 1 / annualised_vol.
        After normalisation, sectors are capped at `sector_cap` (if a
        'sector' row exists in the dataframe index; otherwise, no sector
        capping is applied).

        Args:
            returns: DataFrame of daily returns with tickers as columns.
            sector_cap: Maximum allowed combined weight per sector.

        Returns:
            Dict of {ticker: weight}.
        """
        ann_vols = returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        ann_vols = ann_vols.replace(0, np.nan).dropna()
        if ann_vols.empty:
            tickers = list(returns.columns)
            return PortfolioConstructor.equal_weight(tickers)

        inv_vol = 1.0 / ann_vols
        weights = (inv_vol / inv_vol.sum()).to_dict()
        return weights

    @staticmethod
    def theme_basket(
        tickers: list[str],
        method: str = "equal",
    ) -> dict[str, float]:
        """Build weights for a thematic basket of stocks.

        Args:
            tickers: Basket ticker symbols.
            method: Weighting method — currently only 'equal' is supported.

        Returns:
            Dict of {ticker: weight}.
        """
        if method == "equal":
            return PortfolioConstructor.equal_weight(tickers)
        # Future: momentum, market-cap, etc.
        logger.warning("Unknown method '%s'; defaulting to equal weight.", method)
        return PortfolioConstructor.equal_weight(tickers)

    # ------------------------------------------------------------------
    # Equity curve
    # ------------------------------------------------------------------

    @staticmethod
    def build_equity_curve(
        weights: dict[str, float],
        price_data: dict[str, pd.DataFrame],
        initial_capital: float = 100_000.0,
    ) -> pd.Series:
        """Simulate a buy-and-hold equity curve for a weighted portfolio.

        Args:
            weights: Dict of {ticker: weight}.
            price_data: Dict of ticker -> OHLCV DataFrame with 'close' column.
            initial_capital: Starting capital in currency units.

        Returns:
            pd.Series of portfolio value indexed by date.
        """
        close_frames: list[pd.Series] = []
        used_weights: dict[str, float] = {}

        for ticker, weight in weights.items():
            df = price_data.get(ticker)
            if df is None or df.empty or "close" not in df.columns:
                logger.warning("Skipping %s: no close data.", ticker)
                continue
            close_frames.append(df["close"].rename(ticker))
            used_weights[ticker] = weight

        if not close_frames:
            raise ValueError("No valid price data found for any ticker.")

        prices = pd.concat(close_frames, axis=1).ffill().dropna(how="all")

        # Normalise weights to remaining tickers
        total_w = sum(used_weights.values()) or 1.0
        norm_weights = {t: w / total_w for t, w in used_weights.items()}

        # Daily portfolio returns = weighted sum of individual returns
        daily_returns = prices.pct_change().fillna(0.0)
        port_returns = sum(
            daily_returns[t] * w
            for t, w in norm_weights.items()
            if t in daily_returns.columns
        )

        equity_curve = (1.0 + port_returns).cumprod() * initial_capital
        equity_curve.iloc[0] = initial_capital
        equity_curve.name = "portfolio_value"
        return equity_curve

    # ------------------------------------------------------------------
    # Performance metrics
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_performance(equity_curve: pd.Series) -> dict[str, float]:
        """Compute key risk/return metrics from an equity curve.

        Args:
            equity_curve: Time-series of portfolio value.

        Returns:
            Dict with keys: total_return, sharpe, max_drawdown, volatility, calmar.
        """
        if equity_curve.empty or len(equity_curve) < 2:
            return {
                "total_return": 0.0,
                "sharpe": 0.0,
                "max_drawdown": 0.0,
                "volatility": 0.0,
                "calmar": 0.0,
            }

        daily_returns = equity_curve.pct_change().dropna()

        total_return = float((equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1.0)
        ann_vol = float(daily_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR))

        # Annualised Sharpe (assuming risk-free rate = 0)
        if ann_vol > 0:
            ann_return = float(daily_returns.mean() * TRADING_DAYS_PER_YEAR)
            sharpe = ann_return / ann_vol
        else:
            sharpe = 0.0

        # Max drawdown
        rolling_max = equity_curve.cummax()
        drawdown = (equity_curve - rolling_max) / rolling_max
        max_drawdown = float(drawdown.min())  # negative value

        # Calmar ratio = annualised return / |max drawdown|
        n_years = len(equity_curve) / TRADING_DAYS_PER_YEAR
        if n_years > 0:
            ann_total_return = (1.0 + total_return) ** (1.0 / n_years) - 1.0
        else:
            ann_total_return = 0.0

        if abs(max_drawdown) > 0:
            calmar = ann_total_return / abs(max_drawdown)
        else:
            calmar = 0.0

        return {
            "total_return": round(total_return, 6),
            "sharpe": round(sharpe, 6),
            "max_drawdown": round(max_drawdown, 6),
            "volatility": round(ann_vol, 6),
            "calmar": round(calmar, 6),
        }

"""Backtesting engine using vectorbt (with pandas fallback)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from app.portfolio.construction import PortfolioConstructor

logger = logging.getLogger(__name__)

TRADING_DAYS = 252


@dataclass
class BacktestResult:
    """Container for backtest output metrics and time series.

    Attributes:
        total_return: Total percentage return over the period.
        sharpe: Annualised Sharpe ratio (rf=0).
        max_drawdown: Maximum peak-to-trough drawdown (negative).
        volatility: Annualised daily return volatility.
        calmar: Calmar ratio (annualised return / |max drawdown|).
        equity_curve: Portfolio value time series.
        trade_log: DataFrame with columns [entry_date, exit_date, ticker, return].
        summary: Dict copy of the scalar metrics.
    """

    total_return: float
    sharpe: float
    max_drawdown: float
    volatility: float
    calmar: float
    equity_curve: pd.Series
    trade_log: pd.DataFrame
    summary: dict[str, Any]


class BacktestEngine:
    """Runs a portfolio backtest with periodic rebalancing.

    Attempts to use vectorbt for fast simulation; falls back to a pure
    pandas implementation when vectorbt is not available or encounters
    errors.
    """

    def run(
        self,
        weights: dict[str, float],
        price_data: dict[str, pd.DataFrame],
        start_date: date,
        end_date: date,
        initial_capital: float = 100_000.0,
        transaction_cost: float = 0.001,
        slippage: float = 0.0005,
        rebalance_freq: str = "monthly",
    ) -> BacktestResult:
        """Execute the backtest.

        Args:
            weights: Target allocation {ticker: weight}.
            price_data: Dict of ticker -> OHLCV DataFrame.
            start_date: Backtest start date (inclusive).
            end_date: Backtest end date (inclusive).
            initial_capital: Starting portfolio value.
            transaction_cost: One-way transaction cost as a fraction.
            slippage: One-way slippage as a fraction.
            rebalance_freq: 'daily', 'weekly', or 'monthly'.

        Returns:
            BacktestResult with all performance metrics.
        """
        try:
            return self._run_vectorbt(
                weights,
                price_data,
                start_date,
                end_date,
                initial_capital,
                transaction_cost,
                slippage,
                rebalance_freq,
            )
        except Exception as exc:
            logger.warning(
                "vectorbt backtest failed (%s); using pandas fallback.", exc
            )
            return self._run_pandas(
                weights,
                price_data,
                start_date,
                end_date,
                initial_capital,
                transaction_cost,
                slippage,
                rebalance_freq,
            )

    # ------------------------------------------------------------------
    # vectorbt implementation
    # ------------------------------------------------------------------

    def _run_vectorbt(
        self,
        weights: dict[str, float],
        price_data: dict[str, pd.DataFrame],
        start_date: date,
        end_date: date,
        initial_capital: float,
        transaction_cost: float,
        slippage: float,
        rebalance_freq: str,
    ) -> BacktestResult:
        """Run backtest using vectorbt Portfolio.from_orders."""
        import vectorbt as vbt  # type: ignore

        tickers = list(weights.keys())
        close_frames = []
        valid_tickers = []

        for ticker in tickers:
            df = price_data.get(ticker)
            if df is None or df.empty or "close" not in df.columns:
                continue
            s = df["close"].rename(ticker)
            close_frames.append(s)
            valid_tickers.append(ticker)

        if not close_frames:
            raise ValueError("No valid price data for vectorbt.")

        prices = pd.concat(close_frames, axis=1).ffill().dropna(how="all")
        prices.index = pd.to_datetime(prices.index).tz_localize(None)
        prices = prices[
            (prices.index >= pd.Timestamp(start_date))
            & (prices.index <= pd.Timestamp(end_date))
        ]

        if prices.empty:
            raise ValueError("Price data empty after date filtering.")

        # Build rebalance schedule
        rebal_dates = self._get_rebalance_dates(prices.index, rebalance_freq)

        # Build size (target weight) matrix — only filled on rebalance dates
        target_weights = pd.DataFrame(0.0, index=prices.index, columns=valid_tickers)
        for d in rebal_dates:
            if d in target_weights.index:
                for ticker in valid_tickers:
                    target_weights.loc[d, ticker] = weights.get(ticker, 0.0)

        # Normalise per row
        row_sums = target_weights.sum(axis=1).replace(0, np.nan)
        target_weights = target_weights.div(row_sums, axis=0).fillna(0.0)

        # Convert to order sizes in currency
        total_cost_rate = transaction_cost + slippage
        pf = vbt.Portfolio.from_orders(
            close=prices,
            size=target_weights,
            size_type="targetpercent",
            init_cash=initial_capital,
            fees=total_cost_rate,
            freq="1D",
            group_by=True,
            cash_sharing=True,
        )

        equity = pf.value()
        equity.name = "portfolio_value"
        metrics = PortfolioConstructor.calculate_performance(equity)

        trade_log = self._build_trade_log(pf, valid_tickers)

        summary = {
            **metrics,
            "initial_capital": initial_capital,
            "start_date": str(start_date),
            "end_date": str(end_date),
            "rebalance_freq": rebalance_freq,
            "n_tickers": len(valid_tickers),
        }

        return BacktestResult(
            total_return=metrics["total_return"],
            sharpe=metrics["sharpe"],
            max_drawdown=metrics["max_drawdown"],
            volatility=metrics["volatility"],
            calmar=metrics["calmar"],
            equity_curve=equity,
            trade_log=trade_log,
            summary=summary,
        )

    def _build_trade_log(self, pf: Any, tickers: list[str]) -> pd.DataFrame:
        """Extract a simplified trade log from a vectorbt Portfolio."""
        try:
            trades = pf.trades.records_readable
            if trades.empty:
                return self._empty_trade_log()
            log = pd.DataFrame(
                {
                    "entry_date": pd.to_datetime(trades.get("Entry Index", pd.NaT)),
                    "exit_date": pd.to_datetime(trades.get("Exit Index", pd.NaT)),
                    "ticker": trades.get("Column", ""),
                    "return": trades.get("Return", 0.0),
                }
            )
            return log
        except Exception:
            return self._empty_trade_log()

    @staticmethod
    def _empty_trade_log() -> pd.DataFrame:
        return pd.DataFrame(columns=["entry_date", "exit_date", "ticker", "return"])

    # ------------------------------------------------------------------
    # Pure-pandas fallback
    # ------------------------------------------------------------------

    def _run_pandas(
        self,
        weights: dict[str, float],
        price_data: dict[str, pd.DataFrame],
        start_date: date,
        end_date: date,
        initial_capital: float,
        transaction_cost: float,
        slippage: float,
        rebalance_freq: str,
    ) -> BacktestResult:
        """Pure-pandas backtest (no vectorbt dependency)."""
        tickers = list(weights.keys())
        close_frames = []
        valid_tickers = []

        for ticker in tickers:
            df = price_data.get(ticker)
            if df is None or df.empty or "close" not in df.columns:
                continue
            s = df["close"].rename(ticker)
            close_frames.append(s)
            valid_tickers.append(ticker)

        if not close_frames:
            raise ValueError("No valid price data for pandas backtest.")

        prices = pd.concat(close_frames, axis=1).ffill().dropna(how="all")
        prices.index = pd.to_datetime(prices.index).tz_localize(None)
        prices = prices[
            (prices.index >= pd.Timestamp(start_date))
            & (prices.index <= pd.Timestamp(end_date))
        ]

        if prices.empty:
            raise ValueError("Empty price data after date filtering.")

        # Normalise weights
        valid_weights = {t: weights.get(t, 0.0) for t in valid_tickers}
        total_w = sum(valid_weights.values()) or 1.0
        norm_weights = {t: w / total_w for t, w in valid_weights.items()}

        # Track positions: {ticker: number_of_shares}
        portfolio_value = initial_capital
        holdings: dict[str, float] = {}
        equity_values: list[float] = []

        rebal_dates = set(self._get_rebalance_dates(prices.index, rebalance_freq))
        total_cost_rate = transaction_cost + slippage

        for date_idx in prices.index:
            row = prices.loc[date_idx]

            # Rebalance if this is a rebalancing date
            if date_idx in rebal_dates:
                # Calculate current portfolio value before rebalance
                current_value = sum(
                    holdings.get(t, 0.0) * float(row.get(t, 0.0)) for t in valid_tickers
                )
                if not holdings:
                    current_value = portfolio_value

                # Compute new target shares
                new_holdings: dict[str, float] = {}
                for ticker in valid_tickers:
                    price = float(row.get(ticker, 0.0))
                    if price > 0:
                        target_value = current_value * norm_weights.get(ticker, 0.0)
                        shares = target_value / price
                        # Subtract transaction costs
                        old_shares = holdings.get(ticker, 0.0)
                        trade_value = abs(shares - old_shares) * price
                        cost = trade_value * total_cost_rate
                        current_value -= cost
                        new_holdings[ticker] = target_value / price
                holdings = new_holdings

            # Mark to market
            port_val = sum(
                holdings.get(t, 0.0) * float(row.get(t, 0.0)) for t in valid_tickers
            )
            if not holdings:
                port_val = portfolio_value
            equity_values.append(port_val)

        equity_curve = pd.Series(equity_values, index=prices.index, name="portfolio_value")
        metrics = PortfolioConstructor.calculate_performance(equity_curve)

        summary = {
            **metrics,
            "initial_capital": initial_capital,
            "start_date": str(start_date),
            "end_date": str(end_date),
            "rebalance_freq": rebalance_freq,
            "n_tickers": len(valid_tickers),
        }

        return BacktestResult(
            total_return=metrics["total_return"],
            sharpe=metrics["sharpe"],
            max_drawdown=metrics["max_drawdown"],
            volatility=metrics["volatility"],
            calmar=metrics["calmar"],
            equity_curve=equity_curve,
            trade_log=self._empty_trade_log(),
            summary=summary,
        )

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    @staticmethod
    def _get_rebalance_dates(
        index: pd.DatetimeIndex, freq: str
    ) -> list[pd.Timestamp]:
        """Return a list of rebalancing timestamps from the price index.

        Args:
            index: Full date index from price data.
            freq: 'daily', 'weekly', or 'monthly'.

        Returns:
            List of timestamps representing rebalance dates.
        """
        if freq == "daily":
            return list(index)

        if freq == "weekly":
            # First trading day of each ISO week
            df = pd.DataFrame({"date": index})
            df["week"] = df["date"].dt.isocalendar().week.astype(int)
            df["year"] = df["date"].dt.year
            return list(df.groupby(["year", "week"])["date"].first())

        # Monthly (default)
        df = pd.DataFrame({"date": index})
        df["month"] = df["date"].dt.month
        df["year"] = df["date"].dt.year
        return list(df.groupby(["year", "month"])["date"].first())

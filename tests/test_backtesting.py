"""Tests for the BacktestEngine class."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from app.backtesting.engine import BacktestEngine, BacktestResult

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TICKERS = ["AAPL", "MSFT", "GOOGL"]
START = date(2022, 1, 1)
END = date(2023, 1, 1)
INITIAL_CAPITAL = 100_000.0


def make_price_data(
    tickers: list[str] = TICKERS,
    start: date = START,
    end: date = END,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Generate synthetic OHLCV price data for testing."""
    rng = np.random.default_rng(seed)
    price_data: dict[str, pd.DataFrame] = {}
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)

    for i, ticker in enumerate(tickers):
        returns = rng.normal(0.0005, 0.015, size=n)
        closes = 100.0 * (1 + i * 0.05) * np.cumprod(1 + returns)
        df = pd.DataFrame(
            {
                "open": closes * 0.999,
                "high": closes * 1.005,
                "low": closes * 0.995,
                "close": closes,
                "volume": rng.integers(1_000_000, 10_000_000, size=n).astype(float),
            },
            index=dates,
        )
        price_data[ticker] = df
    return price_data


@pytest.fixture()
def backtest_result() -> BacktestResult:
    """Run a backtest and return the result for multiple tests to reuse."""
    engine = BacktestEngine()
    weights = {t: 1.0 / len(TICKERS) for t in TICKERS}
    price_data = make_price_data()
    return engine.run(
        weights=weights,
        price_data=price_data,
        start_date=START,
        end_date=END,
        initial_capital=INITIAL_CAPITAL,
        rebalance_freq="monthly",
    )


# ---------------------------------------------------------------------------
# BacktestResult structure
# ---------------------------------------------------------------------------


class TestBacktestResultFields:
    """Ensure BacktestResult contains all required fields with correct types."""

    def test_has_total_return(self, backtest_result: BacktestResult) -> None:
        """total_return must exist on the result."""
        assert hasattr(backtest_result, "total_return")

    def test_total_return_is_float(self, backtest_result: BacktestResult) -> None:
        """total_return must be a float."""
        assert isinstance(backtest_result.total_return, float)

    def test_has_sharpe(self, backtest_result: BacktestResult) -> None:
        """sharpe must exist on the result."""
        assert hasattr(backtest_result, "sharpe")

    def test_sharpe_is_float(self, backtest_result: BacktestResult) -> None:
        """sharpe must be a float."""
        assert isinstance(backtest_result.sharpe, float)

    def test_has_max_drawdown(self, backtest_result: BacktestResult) -> None:
        """max_drawdown must exist."""
        assert hasattr(backtest_result, "max_drawdown")

    def test_max_drawdown_non_positive(self, backtest_result: BacktestResult) -> None:
        """max_drawdown should be <= 0."""
        assert backtest_result.max_drawdown <= 0.0

    def test_has_volatility(self, backtest_result: BacktestResult) -> None:
        """volatility must exist."""
        assert hasattr(backtest_result, "volatility")

    def test_volatility_non_negative(self, backtest_result: BacktestResult) -> None:
        """volatility should be >= 0."""
        assert backtest_result.volatility >= 0.0

    def test_has_calmar(self, backtest_result: BacktestResult) -> None:
        """calmar must exist."""
        assert hasattr(backtest_result, "calmar")

    def test_calmar_is_float(self, backtest_result: BacktestResult) -> None:
        """calmar must be a float."""
        assert isinstance(backtest_result.calmar, float)

    def test_has_equity_curve(self, backtest_result: BacktestResult) -> None:
        """equity_curve must exist."""
        assert hasattr(backtest_result, "equity_curve")

    def test_equity_curve_is_series(self, backtest_result: BacktestResult) -> None:
        """equity_curve must be a pd.Series."""
        assert isinstance(backtest_result.equity_curve, pd.Series)

    def test_equity_curve_not_empty(self, backtest_result: BacktestResult) -> None:
        """equity_curve must not be empty."""
        assert len(backtest_result.equity_curve) > 0

    def test_equity_curve_positive(self, backtest_result: BacktestResult) -> None:
        """All equity curve values must be positive."""
        assert (backtest_result.equity_curve > 0).all()

    def test_has_trade_log(self, backtest_result: BacktestResult) -> None:
        """trade_log must exist."""
        assert hasattr(backtest_result, "trade_log")

    def test_trade_log_is_dataframe(self, backtest_result: BacktestResult) -> None:
        """trade_log must be a pd.DataFrame."""
        assert isinstance(backtest_result.trade_log, pd.DataFrame)

    def test_has_summary(self, backtest_result: BacktestResult) -> None:
        """summary must exist."""
        assert hasattr(backtest_result, "summary")

    def test_summary_is_dict(self, backtest_result: BacktestResult) -> None:
        """summary must be a dict."""
        assert isinstance(backtest_result.summary, dict)

    def test_summary_has_expected_keys(self, backtest_result: BacktestResult) -> None:
        """summary must contain core metric keys."""
        expected = {"total_return", "sharpe", "max_drawdown", "volatility"}
        assert expected.issubset(set(backtest_result.summary.keys()))


# ---------------------------------------------------------------------------
# BacktestEngine behaviour
# ---------------------------------------------------------------------------


class TestBacktestEngineBehaviour:
    """Tests for BacktestEngine run logic."""

    def test_monthly_rebalance(self) -> None:
        """Monthly rebalancing should return a valid result."""
        engine = BacktestEngine()
        weights = {t: 1.0 / len(TICKERS) for t in TICKERS}
        result = engine.run(
            weights=weights,
            price_data=make_price_data(),
            start_date=START,
            end_date=END,
            rebalance_freq="monthly",
        )
        assert isinstance(result, BacktestResult)

    def test_weekly_rebalance(self) -> None:
        """Weekly rebalancing should return a valid result."""
        engine = BacktestEngine()
        weights = {t: 1.0 / len(TICKERS) for t in TICKERS}
        result = engine.run(
            weights=weights,
            price_data=make_price_data(),
            start_date=START,
            end_date=END,
            rebalance_freq="weekly",
        )
        assert isinstance(result, BacktestResult)

    def test_different_weights_give_different_returns(self) -> None:
        """Two different weight schemes should produce different total returns."""
        engine = BacktestEngine()
        price_data = make_price_data()

        weights_a = {"AAPL": 1.0, "MSFT": 0.0, "GOOGL": 0.0}
        weights_b = {"AAPL": 0.0, "MSFT": 1.0, "GOOGL": 0.0}

        result_a = engine.run(weights_a, price_data, START, END)
        result_b = engine.run(weights_b, price_data, START, END)

        # They should generally differ (extremely unlikely to be identical)
        assert result_a.total_return != result_b.total_return or result_a.volatility != result_b.volatility

    def test_handles_missing_tickers_gracefully(self) -> None:
        """Engine should fall back and not crash when some tickers have no data."""
        engine = BacktestEngine()
        weights = {"AAPL": 0.5, "GHOST": 0.5}  # GHOST has no price data
        price_data = make_price_data(["AAPL"])
        result = engine.run(weights, price_data, START, END)
        assert isinstance(result, BacktestResult)

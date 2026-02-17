"""Tests for the PortfolioConstructor class."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from app.portfolio.construction import PortfolioConstructor

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN"]
INITIAL_CAPITAL = 100_000.0


def make_price_data(
    tickers: list[str] = TICKERS,
    n_days: int = 252,
    start_price: float = 100.0,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Generate synthetic OHLCV price data for testing."""
    rng = np.random.default_rng(seed)
    price_data: dict[str, pd.DataFrame] = {}
    dates = pd.date_range(end=date.today(), periods=n_days, freq="B")

    for i, ticker in enumerate(tickers):
        returns = rng.normal(0.0005, 0.015, size=n_days)
        closes = start_price * (1 + i * 0.1) * np.cumprod(1 + returns)
        df = pd.DataFrame(
            {
                "open": closes * 0.999,
                "high": closes * 1.005,
                "low": closes * 0.995,
                "close": closes,
                "volume": rng.integers(1_000_000, 10_000_000, size=n_days).astype(float),
            },
            index=dates,
        )
        price_data[ticker] = df
    return price_data


def make_returns(
    tickers: list[str] = TICKERS,
    n_days: int = 252,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic daily returns DataFrame."""
    rng = np.random.default_rng(seed)
    data = rng.normal(0.0005, 0.015, size=(n_days, len(tickers)))
    return pd.DataFrame(data, columns=tickers)


# ---------------------------------------------------------------------------
# equal_weight tests
# ---------------------------------------------------------------------------


class TestEqualWeight:
    """Tests for PortfolioConstructor.equal_weight."""

    def test_weights_sum_to_one(self) -> None:
        """Equal weights must sum to exactly 1.0."""
        weights = PortfolioConstructor.equal_weight(TICKERS)
        assert math.isclose(sum(weights.values()), 1.0, rel_tol=1e-9)

    def test_all_weights_equal(self) -> None:
        """Every weight should be 1/n."""
        n = len(TICKERS)
        weights = PortfolioConstructor.equal_weight(TICKERS)
        expected = 1.0 / n
        for w in weights.values():
            assert math.isclose(w, expected, rel_tol=1e-9)

    def test_single_ticker(self) -> None:
        """Single ticker should get weight 1.0."""
        weights = PortfolioConstructor.equal_weight(["AAPL"])
        assert weights == {"AAPL": 1.0}

    def test_raises_on_empty(self) -> None:
        """Empty ticker list should raise ValueError."""
        with pytest.raises(ValueError):
            PortfolioConstructor.equal_weight([])

    def test_returns_all_tickers(self) -> None:
        """All supplied tickers should appear in the result."""
        weights = PortfolioConstructor.equal_weight(TICKERS)
        assert set(weights.keys()) == set(TICKERS)


# ---------------------------------------------------------------------------
# volatility_adjusted tests
# ---------------------------------------------------------------------------


class TestVolatilityAdjusted:
    """Tests for PortfolioConstructor.volatility_adjusted."""

    def test_weights_sum_to_one(self) -> None:
        """Volatility-adjusted weights must sum to 1.0."""
        returns = make_returns()
        weights = PortfolioConstructor.volatility_adjusted(returns)
        assert math.isclose(sum(weights.values()), 1.0, rel_tol=1e-6)

    def test_higher_vol_gets_lower_weight(self) -> None:
        """A ticker with higher volatility should receive a lower weight."""
        rng = np.random.default_rng(0)
        low_vol = rng.normal(0, 0.005, 252)
        high_vol = rng.normal(0, 0.05, 252)
        returns = pd.DataFrame({"LOW": low_vol, "HIGH": high_vol})
        weights = PortfolioConstructor.volatility_adjusted(returns)
        assert weights["LOW"] > weights["HIGH"]

    def test_all_tickers_present(self) -> None:
        """All tickers should appear in the result."""
        returns = make_returns()
        weights = PortfolioConstructor.volatility_adjusted(returns)
        assert set(weights.keys()) == set(TICKERS)

    def test_all_weights_positive(self) -> None:
        """All weights should be non-negative."""
        returns = make_returns()
        weights = PortfolioConstructor.volatility_adjusted(returns)
        for w in weights.values():
            assert w >= 0.0


# ---------------------------------------------------------------------------
# build_equity_curve tests
# ---------------------------------------------------------------------------


class TestEquityCurve:
    """Tests for PortfolioConstructor.build_equity_curve."""

    def test_starts_at_initial_capital(self) -> None:
        """The equity curve should start at (or very near) initial capital."""
        price_data = make_price_data()
        weights = PortfolioConstructor.equal_weight(TICKERS)
        eq = PortfolioConstructor.build_equity_curve(weights, price_data, INITIAL_CAPITAL)
        # The first value should be initial_capital (set explicitly)
        assert math.isclose(eq.iloc[0], INITIAL_CAPITAL, rel_tol=1e-6)

    def test_returns_series(self) -> None:
        """build_equity_curve should return a pd.Series."""
        price_data = make_price_data()
        weights = PortfolioConstructor.equal_weight(TICKERS)
        eq = PortfolioConstructor.build_equity_curve(weights, price_data, INITIAL_CAPITAL)
        assert isinstance(eq, pd.Series)

    def test_length_matches_price_data(self) -> None:
        """Equity curve length should match the available trading days."""
        n = 100
        price_data = make_price_data(n_days=n)
        weights = PortfolioConstructor.equal_weight(TICKERS)
        eq = PortfolioConstructor.build_equity_curve(weights, price_data, INITIAL_CAPITAL)
        assert len(eq) == n

    def test_values_are_positive(self) -> None:
        """All equity curve values should be positive."""
        price_data = make_price_data()
        weights = PortfolioConstructor.equal_weight(TICKERS)
        eq = PortfolioConstructor.build_equity_curve(weights, price_data, INITIAL_CAPITAL)
        assert (eq > 0).all()

    def test_raises_on_no_data(self) -> None:
        """Should raise ValueError when no valid price data is available."""
        weights = {"AAPL": 1.0}
        with pytest.raises(ValueError):
            PortfolioConstructor.build_equity_curve(weights, {}, INITIAL_CAPITAL)


# ---------------------------------------------------------------------------
# calculate_performance tests
# ---------------------------------------------------------------------------


class TestCalculatePerformance:
    """Tests for PortfolioConstructor.calculate_performance."""

    def test_returns_expected_keys(self) -> None:
        """Performance dict must contain all expected keys."""
        price_data = make_price_data()
        weights = PortfolioConstructor.equal_weight(TICKERS)
        eq = PortfolioConstructor.build_equity_curve(weights, price_data, INITIAL_CAPITAL)
        perf = PortfolioConstructor.calculate_performance(eq)
        expected_keys = {"total_return", "sharpe", "max_drawdown", "volatility", "calmar"}
        assert expected_keys.issubset(set(perf.keys()))

    def test_all_values_are_floats(self) -> None:
        """All performance metric values should be floats."""
        price_data = make_price_data()
        weights = PortfolioConstructor.equal_weight(TICKERS)
        eq = PortfolioConstructor.build_equity_curve(weights, price_data, INITIAL_CAPITAL)
        perf = PortfolioConstructor.calculate_performance(eq)
        for key, val in perf.items():
            assert isinstance(val, float), f"{key} is not a float: {type(val)}"

    def test_max_drawdown_non_positive(self) -> None:
        """Max drawdown must be <= 0."""
        price_data = make_price_data()
        weights = PortfolioConstructor.equal_weight(TICKERS)
        eq = PortfolioConstructor.build_equity_curve(weights, price_data, INITIAL_CAPITAL)
        perf = PortfolioConstructor.calculate_performance(eq)
        assert perf["max_drawdown"] <= 0.0

    def test_volatility_non_negative(self) -> None:
        """Volatility must be >= 0."""
        price_data = make_price_data()
        weights = PortfolioConstructor.equal_weight(TICKERS)
        eq = PortfolioConstructor.build_equity_curve(weights, price_data, INITIAL_CAPITAL)
        perf = PortfolioConstructor.calculate_performance(eq)
        assert perf["volatility"] >= 0.0

    def test_empty_series_returns_zeros(self) -> None:
        """Empty equity curve should return zero metrics."""
        perf = PortfolioConstructor.calculate_performance(pd.Series([], dtype=float))
        assert perf["total_return"] == 0.0
        assert perf["sharpe"] == 0.0

"""Tests for the ComparisonEngine class."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.comparison.engine import ComparisonEngine, ComparisonResult

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

USER_TICKERS = ["AAPL", "MSFT", "JPM"]
AI_TICKERS = ["AAPL", "NVDA", "GOOGL"]
START = date(2023, 1, 1)
END = date(2024, 1, 1)
INITIAL_CAPITAL = 100_000.0


def make_price_data(
    tickers: list[str],
    start: date = START,
    end: date = END,
    seed: int = 99,
) -> dict[str, pd.DataFrame]:
    """Synthetic OHLCV price data."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)
    price_data: dict[str, pd.DataFrame] = {}
    for i, ticker in enumerate(tickers):
        returns = rng.normal(0.0003 * (i + 1), 0.012, size=n)
        closes = 100.0 * np.cumprod(1 + returns)
        df = pd.DataFrame(
            {
                "open": closes * 0.999,
                "high": closes * 1.004,
                "low": closes * 0.996,
                "close": closes,
                "volume": rng.integers(500_000, 5_000_000, size=n).astype(float),
            },
            index=dates,
        )
        price_data[ticker] = df
    return price_data


class FakePosition:
    """Minimal mock for UserPosition."""

    def __init__(self, ticker: str, quantity: float, avg_price: float, sector: str = "Tech") -> None:
        self.ticker = ticker
        self.quantity = quantity
        self.avg_price = avg_price
        self.sector = sector
        self.entry_date = START


def make_user_positions() -> list[FakePosition]:
    """Create a list of fake user positions."""
    return [
        FakePosition("AAPL", 50, 150.0, "Technology"),
        FakePosition("MSFT", 30, 300.0, "Technology"),
        FakePosition("JPM", 20, 140.0, "Financials"),
    ]


@pytest.fixture()
def comparison_result() -> ComparisonResult:
    """Run a comparison and return the result."""
    all_tickers = list(set(USER_TICKERS + AI_TICKERS))
    price_data = make_price_data(all_tickers)
    ai_weights = {t: 1.0 / len(AI_TICKERS) for t in AI_TICKERS}
    user_positions = make_user_positions()

    engine = ComparisonEngine()
    return engine.compare(
        user_positions=user_positions,
        ai_weights=ai_weights,
        price_data=price_data,
        start_date=START,
        end_date=END,
        initial_capital=INITIAL_CAPITAL,
    )


# ---------------------------------------------------------------------------
# ComparisonResult fields
# ---------------------------------------------------------------------------


class TestComparisonResultFields:
    """Verify all required fields exist and have correct types."""

    def test_has_total_return_user(self, comparison_result: ComparisonResult) -> None:
        assert hasattr(comparison_result, "total_return_user")

    def test_has_total_return_ai(self, comparison_result: ComparisonResult) -> None:
        assert hasattr(comparison_result, "total_return_ai")

    def test_has_sharpe_user(self, comparison_result: ComparisonResult) -> None:
        assert hasattr(comparison_result, "sharpe_user")

    def test_has_sharpe_ai(self, comparison_result: ComparisonResult) -> None:
        assert hasattr(comparison_result, "sharpe_ai")

    def test_has_max_drawdown_user(self, comparison_result: ComparisonResult) -> None:
        assert hasattr(comparison_result, "max_drawdown_user")

    def test_has_max_drawdown_ai(self, comparison_result: ComparisonResult) -> None:
        assert hasattr(comparison_result, "max_drawdown_ai")

    def test_has_volatility_user(self, comparison_result: ComparisonResult) -> None:
        assert hasattr(comparison_result, "volatility_user")

    def test_has_volatility_ai(self, comparison_result: ComparisonResult) -> None:
        assert hasattr(comparison_result, "volatility_ai")

    def test_has_overlap_pct(self, comparison_result: ComparisonResult) -> None:
        assert hasattr(comparison_result, "overlap_pct")

    def test_has_sector_allocation_user(self, comparison_result: ComparisonResult) -> None:
        assert hasattr(comparison_result, "sector_allocation_user")

    def test_has_sector_allocation_ai(self, comparison_result: ComparisonResult) -> None:
        assert hasattr(comparison_result, "sector_allocation_ai")

    def test_has_outperformance(self, comparison_result: ComparisonResult) -> None:
        assert hasattr(comparison_result, "outperformance")

    def test_has_equity_curve_user(self, comparison_result: ComparisonResult) -> None:
        assert hasattr(comparison_result, "equity_curve_user")

    def test_has_equity_curve_ai(self, comparison_result: ComparisonResult) -> None:
        assert hasattr(comparison_result, "equity_curve_ai")

    def test_has_position_table(self, comparison_result: ComparisonResult) -> None:
        assert hasattr(comparison_result, "position_table")

    def test_equity_curves_are_series(self, comparison_result: ComparisonResult) -> None:
        assert isinstance(comparison_result.equity_curve_user, pd.Series)
        assert isinstance(comparison_result.equity_curve_ai, pd.Series)

    def test_position_table_is_dataframe(self, comparison_result: ComparisonResult) -> None:
        assert isinstance(comparison_result.position_table, pd.DataFrame)


# ---------------------------------------------------------------------------
# overlap_pct
# ---------------------------------------------------------------------------


class TestOverlapPct:
    """Tests for the overlap_pct metric."""

    def test_overlap_pct_between_zero_and_one(self, comparison_result: ComparisonResult) -> None:
        """overlap_pct must be in [0, 1]."""
        assert 0.0 <= comparison_result.overlap_pct <= 1.0

    def test_full_overlap_equals_one(self) -> None:
        """Identical user and AI tickers should give overlap_pct = 1.0."""
        tickers = ["AAPL", "MSFT"]
        price_data = make_price_data(tickers)
        ai_weights = {t: 0.5 for t in tickers}
        positions = [FakePosition("AAPL", 10, 100.0), FakePosition("MSFT", 10, 200.0)]
        engine = ComparisonEngine()
        result = engine.compare(positions, ai_weights, price_data, START, END)
        assert math.isclose(result.overlap_pct, 1.0, rel_tol=1e-6)

    def test_zero_overlap(self) -> None:
        """Completely different tickers should give overlap_pct = 0.0."""
        price_data = make_price_data(["AAPL", "JPM"])
        ai_weights = {"AAPL": 1.0}
        positions = [FakePosition("JPM", 10, 150.0, "Financials")]
        engine = ComparisonEngine()
        result = engine.compare(positions, ai_weights, price_data, START, END)
        assert math.isclose(result.overlap_pct, 0.0, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# outperformance
# ---------------------------------------------------------------------------


class TestOutperformance:
    """Tests for the outperformance metric."""

    def test_outperformance_equals_ai_minus_user(self, comparison_result: ComparisonResult) -> None:
        """outperformance must equal AI return minus user return."""
        expected = comparison_result.total_return_ai - comparison_result.total_return_user
        assert math.isclose(
            comparison_result.outperformance,
            expected,
            abs_tol=1e-6,
        )

    def test_outperformance_is_float(self, comparison_result: ComparisonResult) -> None:
        """outperformance must be a float."""
        assert isinstance(comparison_result.outperformance, float)


# ---------------------------------------------------------------------------
# position_table
# ---------------------------------------------------------------------------


class TestPositionTable:
    """Tests for the position_table DataFrame."""

    def test_position_table_has_required_columns(self, comparison_result: ComparisonResult) -> None:
        """Position table should contain ticker, user_weight, ai_weight, diff."""
        required = {"ticker", "user_weight", "ai_weight", "diff"}
        assert required.issubset(set(comparison_result.position_table.columns))

    def test_position_table_covers_all_tickers(self, comparison_result: ComparisonResult) -> None:
        """All user and AI tickers should appear in the position table."""
        all_expected = set(USER_TICKERS) | set(AI_TICKERS)
        table_tickers = set(comparison_result.position_table["ticker"].tolist())
        assert all_expected.issubset(table_tickers)

    def test_diff_equals_ai_minus_user_weight(self, comparison_result: ComparisonResult) -> None:
        """The diff column should equal ai_weight - user_weight for each row."""
        df = comparison_result.position_table
        for _, row in df.iterrows():
            assert math.isclose(row["diff"], row["ai_weight"] - row["user_weight"], abs_tol=1e-6)

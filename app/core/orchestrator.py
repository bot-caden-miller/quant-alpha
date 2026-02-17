"""Central orchestrator wiring together all subsystems."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any

from app.backtesting.engine import BacktestEngine, BacktestResult
from app.comparison.engine import ComparisonEngine, ComparisonResult
from app.config.settings import Settings
from app.data.provider import DataProvider
from app.execution.alpaca import AlpacaExecutor
from app.models.database import InvestmentModel, ModelBacktest, get_session
from app.portfolio.construction import PortfolioConstructor
from app.strategies.temperature import TemperatureModelBuilder, get_parameters_for_temperature

logger = logging.getLogger(__name__)


class Orchestrator:
    """High-level façade that coordinates data, strategy, execution, and storage.

    Use this class in scripts and API routes to avoid coupling business
    logic directly to the transport layer.
    """

    def __init__(self, settings: Settings) -> None:
        """Initialise all subsystems.

        Args:
            settings: Application settings instance.
        """
        self.settings = settings
        self.provider = DataProvider(settings)
        self.executor = AlpacaExecutor(settings)
        self.backtester = BacktestEngine()
        self.comparator = ComparisonEngine()
        self.constructor = PortfolioConstructor()
        self.builder = TemperatureModelBuilder()

    # ------------------------------------------------------------------
    # Model creation
    # ------------------------------------------------------------------

    def create_model(
        self,
        name: str,
        temperature: float,
        tickers: list[str],
        lookback_days: int = 365,
    ) -> InvestmentModel:
        """Build and persist an investment model.

        Fetches historical prices, runs the temperature model builder,
        stores the resulting model and a quick performance summary.

        Args:
            name: Unique model name.
            temperature: Risk temperature [0, 1].
            tickers: Candidate tickers.
            lookback_days: Days of history for scoring.

        Returns:
            Persisted InvestmentModel ORM object.
        """
        end = date.today()
        start = end - timedelta(days=lookback_days)
        logger.info("Fetching price data for %d tickers...", len(tickers))
        price_data = self.provider.get_historical_prices(tickers, start, end)

        logger.info("Building model at temperature=%.2f...", temperature)
        weights = self.builder.build(tickers, temperature, price_data)
        params = get_parameters_for_temperature(temperature)

        # Quick equity curve for performance summary
        try:
            eq = self.constructor.build_equity_curve(weights, price_data)
            perf = self.constructor.calculate_performance(eq)
        except Exception as exc:
            logger.warning("Perf summary failed: %s", exc)
            perf = {}

        with get_session() as session:
            model = InvestmentModel(name=name, temperature=temperature)
            model.set_parameters(
                {**params.to_dict(), "weights": weights, "tickers": list(weights.keys())}
            )
            model.set_performance_summary(perf)
            session.add(model)
            session.commit()
            session.refresh(model)
            return model

    # ------------------------------------------------------------------
    # Backtesting
    # ------------------------------------------------------------------

    def run_backtest(
        self,
        model_id: int,
        start_date: date,
        end_date: date,
        initial_capital: float = 100_000.0,
    ) -> ModelBacktest:
        """Run and persist a backtest for a stored model.

        Args:
            model_id: Primary key of the InvestmentModel.
            start_date: Backtest start date.
            end_date: Backtest end date.
            initial_capital: Starting capital.

        Returns:
            Persisted ModelBacktest ORM object.

        Raises:
            ValueError: If the model is not found or has no weights.
        """
        with get_session() as session:
            model = session.get(InvestmentModel, model_id)
            if model is None:
                raise ValueError(f"Model {model_id} not found.")

            params = model.get_parameters()
            weights: dict[str, float] = params.get("weights", {})
            if not weights:
                raise ValueError(f"Model {model_id} has no weights defined.")

            tickers = list(weights.keys())
            logger.info("Fetching data for backtest (%s to %s)...", start_date, end_date)
            price_data = self.provider.get_historical_prices(tickers, start_date, end_date)

            logger.info("Running backtest for model %d...", model_id)
            result: BacktestResult = self.backtester.run(
                weights=weights,
                price_data=price_data,
                start_date=start_date,
                end_date=end_date,
                initial_capital=initial_capital,
                rebalance_freq=params.get("rebalance_freq", "monthly"),
            )

            bt = ModelBacktest(
                model_id=model_id,
                start_date=start_date,
                end_date=end_date,
                total_return=result.total_return,
                sharpe=result.sharpe,
                max_drawdown=result.max_drawdown,
                volatility=result.volatility,
            )
            bt.set_equity_curve(result.equity_curve.tolist())
            session.add(bt)
            session.commit()
            session.refresh(bt)
            return bt

    # ------------------------------------------------------------------
    # Advice generation
    # ------------------------------------------------------------------

    def generate_advice(
        self,
        temperature: float,
        tickers: list[str],
        user_portfolio_id: int | None = None,
    ) -> dict[str, Any]:
        """Generate structured investment advice.

        Args:
            temperature: Risk tolerance scalar.
            tickers: Candidate tickers.
            user_portfolio_id: Optional user portfolio to compare against.

        Returns:
            Structured advice dict matching the API response schema.
        """
        end = date.today()
        start = end - timedelta(days=180)
        price_data = self.provider.get_historical_prices(tickers, start, end)
        weights = self.builder.build(tickers, temperature, price_data)
        params = get_parameters_for_temperature(temperature)

        try:
            eq_ai = self.constructor.build_equity_curve(weights, price_data)
            perf_ai = self.constructor.calculate_performance(eq_ai)
        except Exception:
            perf_ai = {"total_return": 0.0, "sharpe": 0.0, "volatility": 0.0}

        comparison: dict[str, Any] = {}
        if user_portfolio_id is not None:
            with get_session() as session:
                from app.models.database import UserPortfolio

                portfolio = session.get(UserPortfolio, user_portfolio_id)
                if portfolio and portfolio.positions:
                    from app.comparison.engine import ComparisonEngine

                    comp_engine = ComparisonEngine()
                    comp_result = comp_engine.compare(
                        portfolio.positions, weights, price_data, start, end
                    )
                    comparison = {
                        "ai_outperformance": comp_result.outperformance > 0,
                        "expected_return_diff": round(comp_result.outperformance, 4),
                        "volatility_diff": round(
                            comp_result.volatility_ai - comp_result.volatility_user, 4
                        ),
                    }

        # Determine market regime heuristic
        avg_momentum = 0.0
        count = 0
        for ticker in tickers:
            df = price_data.get(ticker)
            if df is not None and not df.empty and "close" in df.columns:
                closes = df["close"].dropna()
                if len(closes) >= 20:
                    avg_momentum += closes.iloc[-1] / closes.iloc[-20] - 1.0
                    count += 1
        avg_momentum = avg_momentum / count if count else 0.0
        market_regime = "bullish" if avg_momentum > 0.02 else ("bearish" if avg_momentum < -0.02 else "neutral")

        warnings: list[str] = []
        if not weights:
            warnings.append("No tickers passed the filter at this temperature.")
        if temperature > 0.8:
            warnings.append("High temperature: elevated risk of significant drawdowns.")

        confidence_score = round(min(0.95, max(0.40, perf_ai.get("sharpe", 0.5) / 3.0)), 2)

        return {
            "model_name": f"alpha-t{temperature:.2f}",
            "temperature": temperature,
            "suggested_allocation": weights,
            "risk_profile": params.description,
            "market_regime": market_regime,
            "confidence_score": confidence_score,
            "comparison_to_user": comparison,
            "warnings": warnings,
        }

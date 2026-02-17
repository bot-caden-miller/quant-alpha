#!/usr/bin/env python3
"""Create and store an investment model at a given temperature.

Usage:
    python scripts/create_model.py --temperature 0.65 --tickers AAPL,MSFT,GOOGL,AMZN,NVDA,META --name "alpha-v1"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config.settings import get_settings
from app.core.orchestrator import Orchestrator
from app.models.database import create_db_and_tables


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Create and store an investment model at a given temperature."
    )
    parser.add_argument(
        "--temperature",
        type=float,
        required=True,
        help="Risk temperature [0.0, 1.0].",
    )
    parser.add_argument(
        "--tickers",
        type=str,
        default="AAPL,MSFT,GOOGL,AMZN,NVDA,META",
        help="Comma-separated list of ticker symbols.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Model name (defaults to alpha-t<temperature>).",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=365,
        help="Days of historical data to use for scoring.",
    )
    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    temperature = float(args.temperature)
    if not 0.0 <= temperature <= 1.0:
        print(f"ERROR: temperature must be between 0.0 and 1.0, got {temperature}")
        sys.exit(1)

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    if not tickers:
        print("ERROR: no tickers provided.")
        sys.exit(1)

    name = args.name or f"alpha-t{temperature:.2f}"

    print(f"Creating model '{name}' at temperature={temperature:.2f}")
    print(f"Tickers: {', '.join(tickers)}")
    print(f"Lookback: {args.lookback_days} days")
    print()

    settings = get_settings()
    create_db_and_tables()
    orchestrator = Orchestrator(settings)

    print("Fetching price data...")
    model = orchestrator.create_model(
        name=name,
        temperature=temperature,
        tickers=tickers,
        lookback_days=args.lookback_days,
    )

    print(f"\n✅ Model created successfully!")
    print(f"   ID          : {model.id}")
    print(f"   Name        : {model.name}")
    print(f"   Temperature : {model.temperature}")

    params = model.get_parameters()
    weights = params.get("weights", {})
    if weights:
        print(f"\n📊 Allocation ({len(weights)} tickers):")
        for ticker, weight in sorted(weights.items(), key=lambda x: -x[1]):
            bar = "█" * int(weight * 40)
            print(f"   {ticker:8s} {bar:40s} {weight * 100:.1f}%")

    perf = model.get_performance_summary()
    if perf:
        print(f"\n📈 Performance Summary (lookback period):")
        print(f"   Total Return : {perf.get('total_return', 0) * 100:.2f}%")
        print(f"   Sharpe Ratio : {perf.get('sharpe', 0):.3f}")
        print(f"   Max Drawdown : {perf.get('max_drawdown', 0) * 100:.2f}%")
        print(f"   Volatility   : {perf.get('volatility', 0) * 100:.2f}%")

    print(f"\nRun a backtest with:")
    print(f"   python scripts/run_backtest.py --model-id {model.id} --start 2022-01-01 --end 2024-01-01")


if __name__ == "__main__":
    main()

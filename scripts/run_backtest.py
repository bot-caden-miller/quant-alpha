#!/usr/bin/env python3
"""Run a backtest for a stored model.

Usage:
    python scripts/run_backtest.py --model-id 1 --start 2022-01-01 --end 2024-01-01
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config.settings import get_settings
from app.core.orchestrator import Orchestrator
from app.models.database import create_db_and_tables


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run a backtest for a stored investment model.")
    parser.add_argument("--model-id", type=int, required=True, help="Model primary key.")
    parser.add_argument(
        "--start",
        type=str,
        default="2022-01-01",
        help="Backtest start date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=str(date.today()),
        help="Backtest end date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=100_000.0,
        help="Initial capital in dollars.",
    )
    parser.add_argument(
        "--transaction-cost",
        type=float,
        default=0.001,
        help="One-way transaction cost fraction.",
    )
    parser.add_argument(
        "--slippage",
        type=float,
        default=0.0005,
        help="One-way slippage fraction.",
    )
    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    try:
        start_date = date.fromisoformat(args.start)
        end_date = date.fromisoformat(args.end)
    except ValueError as exc:
        print(f"ERROR: Invalid date format: {exc}")
        sys.exit(1)

    if start_date >= end_date:
        print("ERROR: start date must be before end date.")
        sys.exit(1)

    print(f"Running backtest for model {args.model_id}...")
    print(f"  Period   : {start_date} → {end_date}")
    print(f"  Capital  : ${args.capital:,.0f}")
    print(f"  Tx cost  : {args.transaction_cost * 100:.2f}%  |  Slippage: {args.slippage * 100:.3f}%")
    print()

    settings = get_settings()
    create_db_and_tables()
    orchestrator = Orchestrator(settings)

    try:
        bt = orchestrator.run_backtest(
            model_id=args.model_id,
            start_date=start_date,
            end_date=end_date,
            initial_capital=args.capital,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    print(f"✅ Backtest #{bt.id} complete!\n")
    print(f"  Total Return  : {bt.total_return * 100:+.2f}%")
    print(f"  Sharpe Ratio  : {bt.sharpe:.3f}")
    print(f"  Max Drawdown  : {bt.max_drawdown * 100:.2f}%")
    print(f"  Volatility    : {bt.volatility * 100:.2f}% (annualised)")

    # Calmar
    n_years = (end_date - start_date).days / 365.25
    ann_return = (1 + bt.total_return) ** (1.0 / max(n_years, 0.01)) - 1
    calmar = ann_return / abs(bt.max_drawdown) if bt.max_drawdown != 0 else 0.0
    print(f"  Calmar Ratio  : {calmar:.3f}")
    print(f"  Period        : {n_years:.1f} years")

    equity_curve = bt.get_equity_curve()
    if equity_curve:
        final_value = equity_curve[-1]
        print(f"\n  Initial capital : ${args.capital:,.2f}")
        print(f"  Final value     : ${final_value:,.2f}")
        print(f"  Net P&L         : ${final_value - args.capital:+,.2f}")


if __name__ == "__main__":
    main()

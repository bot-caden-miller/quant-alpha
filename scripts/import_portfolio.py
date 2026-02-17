#!/usr/bin/env python3
"""Import a portfolio from CSV.

Usage:
    python scripts/import_portfolio.py --file data/example_portfolio.csv --name "My Portfolio"
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config.settings import get_settings
from app.data.provider import DataProvider
from app.models.database import UserPortfolio, UserPosition, create_db_and_tables, get_session


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Import a portfolio from a CSV file.")
    parser.add_argument(
        "--file",
        type=str,
        default="data/example_portfolio.csv",
        help="Path to the CSV file.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="My Portfolio",
        help="Portfolio name.",
    )
    parser.add_argument(
        "--enrich-sectors",
        action="store_true",
        default=False,
        help="Look up sector info from yfinance (slower).",
    )
    return parser.parse_args()


def parse_csv(filepath: str) -> list[dict]:
    """Read and parse the portfolio CSV file.

    Expected columns: ticker, quantity, average_price, entry_date
    Optional columns: sector, notes

    Args:
        filepath: Path to the CSV file.

    Returns:
        List of row dicts.
    """
    rows = []
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ticker = row.get("ticker", "").strip().upper()
            if not ticker:
                continue
            rows.append(
                {
                    "ticker": ticker,
                    "quantity": float(row.get("quantity", 0)),
                    "avg_price": float(
                        row.get("average_price", row.get("avg_price", 0))
                    ),
                    "entry_date": date.fromisoformat(
                        row.get("entry_date", str(date.today()))
                    ),
                    "sector": row.get("sector") or None,
                    "notes": row.get("notes") or None,
                }
            )
    return rows


def main() -> None:
    """Main entry point."""
    args = parse_args()

    file_path = Path(args.file)
    if not file_path.exists():
        print(f"ERROR: File not found: {file_path}")
        sys.exit(1)

    print(f"Importing portfolio from {file_path}...")
    rows = parse_csv(str(file_path))

    if not rows:
        print("ERROR: No valid rows found in CSV.")
        sys.exit(1)

    print(f"Found {len(rows)} positions.")

    settings = get_settings()
    create_db_and_tables()

    # Optionally enrich with current prices and sectors
    tickers = [r["ticker"] for r in rows]
    current_prices: dict[str, float] = {}
    sectors: dict[str, str] = {}

    provider = DataProvider(settings)

    print("Fetching current prices...")
    try:
        current_prices = provider.get_current_prices(tickers)
    except Exception as exc:
        print(f"  Warning: could not fetch prices: {exc}")

    if args.enrich_sectors:
        print("Fetching sector info (this may take a moment)...")
        for ticker in tickers:
            try:
                sectors[ticker] = provider.get_sector(ticker)
            except Exception as exc:
                print(f"  Warning: sector lookup failed for {ticker}: {exc}")
                sectors[ticker] = "Unknown"

    # Store to DB
    with get_session() as session:
        portfolio = UserPortfolio(name=args.name)
        session.add(portfolio)
        session.flush()

        positions: list[UserPosition] = []
        for row in rows:
            sector = row.get("sector") or sectors.get(row["ticker"])
            pos = UserPosition(
                portfolio_id=portfolio.id,
                ticker=row["ticker"],
                quantity=row["quantity"],
                avg_price=row["avg_price"],
                entry_date=row["entry_date"],
                sector=sector,
                notes=row.get("notes"),
            )
            session.add(pos)
            positions.append(pos)

        session.commit()
        session.refresh(portfolio)

    print(f"\n✅ Portfolio '{args.name}' imported successfully!")
    print(f"   ID: {portfolio.id}")
    print()

    total_cost = 0.0
    total_value = 0.0
    print(f"{'Ticker':<8} {'Qty':>8} {'Avg Price':>12} {'Curr Price':>12} {'Cost Basis':>14} {'P&L':>12}")
    print("-" * 70)
    for pos, row in zip(positions, rows):
        cost = row["quantity"] * row["avg_price"]
        cp = current_prices.get(row["ticker"], row["avg_price"])
        value = row["quantity"] * cp
        pnl = value - cost
        total_cost += cost
        total_value += value
        pnl_str = f"${pnl:+,.2f}"
        print(
            f"{row['ticker']:<8} {row['quantity']:>8.0f} {row['avg_price']:>12.2f} "
            f"{cp:>12.2f} ${cost:>12,.2f} {pnl_str:>12}"
        )

    print("-" * 70)
    total_pnl = total_value - total_cost
    print(
        f"{'TOTAL':<8} {'':>8} {'':>12} {'':>12} ${total_cost:>12,.2f} ${total_pnl:>+12,.2f}"
    )
    print(f"\nTotal P&L: {total_pnl / total_cost * 100:+.2f}%")


if __name__ == "__main__":
    main()

"""Portfolio API routes."""

from __future__ import annotations

import csv
import io
import logging
from datetime import date, datetime
from typing import Optional

from fastapi import APIRouter, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.config.settings import get_settings
from app.data.provider import DataProvider
from app.models.database import UserPortfolio, UserPosition, get_session
from app.portfolio.construction import PortfolioConstructor

logger = logging.getLogger(__name__)
router = APIRouter()

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class PositionIn(BaseModel):
    """Request body for manually adding a position."""

    portfolio_id: int
    ticker: str
    quantity: float
    avg_price: float
    entry_date: date
    sector: Optional[str] = None
    notes: Optional[str] = None


class PositionOut(BaseModel):
    """Response schema for a single position."""

    id: Optional[int]
    ticker: str
    quantity: float
    avg_price: float
    entry_date: date
    sector: Optional[str]
    notes: Optional[str]
    current_price: Optional[float] = None
    unrealized_pnl: Optional[float] = None


class PortfolioOut(BaseModel):
    """Response schema for a portfolio."""

    id: Optional[int]
    name: str
    imported_at: datetime
    positions: list[PositionOut]
    total_value: float


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/import-csv", status_code=status.HTTP_201_CREATED)
async def import_csv(
    file: UploadFile,
    portfolio_name: str = "Imported Portfolio",
) -> dict:
    """Upload a CSV file and import positions into a new portfolio.

    Expected CSV columns: ticker, quantity, average_price, entry_date
    Optional columns: sector, notes

    Args:
        file: Uploaded CSV file.
        portfolio_name: Name for the new portfolio.

    Returns:
        Dict with portfolio_id and number of positions imported.
    """
    content = await file.read()
    text = content.decode("utf-8")
    reader = csv.DictReader(io.StringIO(text))

    positions: list[UserPosition] = []
    for row in reader:
        ticker = row.get("ticker", "").strip().upper()
        if not ticker:
            continue
        try:
            pos = UserPosition(
                ticker=ticker,
                quantity=float(row.get("quantity", 0)),
                avg_price=float(row.get("average_price", row.get("avg_price", 0))),
                entry_date=date.fromisoformat(str(row.get("entry_date", date.today()))),
                sector=row.get("sector") or None,
                notes=row.get("notes") or None,
            )
            positions.append(pos)
        except Exception as exc:
            logger.warning("Skipping row %s: %s", row, exc)

    if not positions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No valid positions found in CSV.",
        )

    with get_session() as session:
        portfolio = UserPortfolio(name=portfolio_name)
        session.add(portfolio)
        session.flush()
        for pos in positions:
            pos.portfolio_id = portfolio.id
            session.add(pos)
        session.commit()
        session.refresh(portfolio)
        portfolio_id = portfolio.id

    return {"portfolio_id": portfolio_id, "positions_imported": len(positions)}


@router.get("/{portfolio_id}", response_model=PortfolioOut)
async def get_portfolio(portfolio_id: int) -> PortfolioOut:
    """Retrieve a portfolio with live current prices and P&L.

    Args:
        portfolio_id: Portfolio primary key.

    Returns:
        PortfolioOut with current values.
    """
    with get_session() as session:
        portfolio = session.get(UserPortfolio, portfolio_id)
        if portfolio is None:
            raise HTTPException(status_code=404, detail="Portfolio not found.")

        tickers = [p.ticker for p in portfolio.positions]
        current_prices: dict[str, float] = {}
        if tickers:
            try:
                provider = DataProvider(get_settings())
                current_prices = provider.get_current_prices(tickers)
            except Exception as exc:
                logger.warning("Could not fetch current prices: %s", exc)

        positions_out: list[PositionOut] = []
        total_value = 0.0
        for pos in portfolio.positions:
            cp = current_prices.get(pos.ticker, pos.avg_price)
            unrealized = (cp - pos.avg_price) * pos.quantity
            total_value += cp * pos.quantity
            positions_out.append(
                PositionOut(
                    id=pos.id,
                    ticker=pos.ticker,
                    quantity=pos.quantity,
                    avg_price=pos.avg_price,
                    entry_date=pos.entry_date,
                    sector=pos.sector,
                    notes=pos.notes,
                    current_price=round(cp, 4),
                    unrealized_pnl=round(unrealized, 4),
                )
            )

        return PortfolioOut(
            id=portfolio.id,
            name=portfolio.name,
            imported_at=portfolio.imported_at,
            positions=positions_out,
            total_value=round(total_value, 2),
        )


@router.post("/position", status_code=status.HTTP_201_CREATED)
async def add_position(position: PositionIn) -> dict:
    """Manually add a position to an existing portfolio.

    Args:
        position: Position details.

    Returns:
        Dict with the new position's id.
    """
    with get_session() as session:
        portfolio = session.get(UserPortfolio, position.portfolio_id)
        if portfolio is None:
            raise HTTPException(status_code=404, detail="Portfolio not found.")
        pos = UserPosition(
            portfolio_id=position.portfolio_id,
            ticker=position.ticker.upper(),
            quantity=position.quantity,
            avg_price=position.avg_price,
            entry_date=position.entry_date,
            sector=position.sector,
            notes=position.notes,
        )
        session.add(pos)
        session.commit()
        session.refresh(pos)
        return {"position_id": pos.id}


@router.get("/{portfolio_id}/equity-curve")
async def get_equity_curve(
    portfolio_id: int,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> dict:
    """Return a time-series equity curve for a portfolio.

    Args:
        portfolio_id: Portfolio primary key.
        start_date: Optional start date.
        end_date: Optional end date.

    Returns:
        Dict with dates and values lists.
    """
    from datetime import timedelta

    with get_session() as session:
        portfolio = session.get(UserPortfolio, portfolio_id)
        if portfolio is None:
            raise HTTPException(status_code=404, detail="Portfolio not found.")

        if not portfolio.positions:
            return {"dates": [], "values": []}

        end = end_date or date.today()
        start = start_date or (end - timedelta(days=365))

        tickers = [p.ticker for p in portfolio.positions]
        provider = DataProvider(get_settings())
        price_data = provider.get_historical_prices(tickers, start, end)

        from app.comparison.engine import ComparisonEngine

        weights = ComparisonEngine._positions_to_weights(portfolio.positions)
        try:
            constructor = PortfolioConstructor()
            eq = constructor.build_equity_curve(weights, price_data, initial_capital=100_000.0)
            return {
                "dates": [str(d.date()) if hasattr(d, "date") else str(d) for d in eq.index],
                "values": [round(v, 2) for v in eq.tolist()],
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.delete("/{portfolio_id}/position/{position_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_position(portfolio_id: int, position_id: int) -> None:
    """Remove a position from a portfolio.

    Args:
        portfolio_id: Portfolio primary key.
        position_id: Position primary key.
    """
    with get_session() as session:
        pos = session.get(UserPosition, position_id)
        if pos is None or pos.portfolio_id != portfolio_id:
            raise HTTPException(status_code=404, detail="Position not found.")
        session.delete(pos)
        session.commit()

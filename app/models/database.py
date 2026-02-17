"""SQLModel table definitions for quant-alpha."""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import List, Optional

from sqlmodel import Field, Relationship, Session, SQLModel, create_engine

from app.config.settings import get_settings


# ---------------------------------------------------------------------------
# UserPosition
# ---------------------------------------------------------------------------


class UserPosition(SQLModel, table=True):
    """Represents a single holding in a user portfolio."""

    __tablename__ = "user_position"

    id: Optional[int] = Field(default=None, primary_key=True)
    portfolio_id: Optional[int] = Field(default=None, foreign_key="user_portfolio.id")
    ticker: str = Field(index=True)
    quantity: float
    avg_price: float
    entry_date: date
    sector: Optional[str] = Field(default=None)
    notes: Optional[str] = Field(default=None)

    portfolio: Optional["UserPortfolio"] = Relationship(back_populates="positions")


# ---------------------------------------------------------------------------
# UserPortfolio
# ---------------------------------------------------------------------------


class UserPortfolio(SQLModel, table=True):
    """A named collection of positions imported or entered by the user."""

    __tablename__ = "user_portfolio"

    id: Optional[int] = Field(default=None, primary_key=True)
    name: str
    imported_at: datetime = Field(default_factory=datetime.utcnow)

    positions: List[UserPosition] = Relationship(back_populates="portfolio")


# ---------------------------------------------------------------------------
# InvestmentModel
# ---------------------------------------------------------------------------


class InvestmentModel(SQLModel, table=True):
    """Persisted AI investment model with its parameters and performance summary."""

    __tablename__ = "investment_model"

    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(index=True)
    temperature: float
    parameters: str = Field(default="{}")  # JSON-serialised ModelParameters dict
    created_at: datetime = Field(default_factory=datetime.utcnow)
    performance_summary: str = Field(default="{}")  # JSON-serialised summary dict

    backtests: List["ModelBacktest"] = Relationship(back_populates="model")

    def get_parameters(self) -> dict:
        """Deserialise and return the parameters dict."""
        return json.loads(self.parameters)

    def set_parameters(self, params: dict) -> None:
        """Serialise and store a parameters dict."""
        self.parameters = json.dumps(params)

    def get_performance_summary(self) -> dict:
        """Deserialise and return the performance summary."""
        return json.loads(self.performance_summary)

    def set_performance_summary(self, summary: dict) -> None:
        """Serialise and store the performance summary."""
        self.performance_summary = json.dumps(summary)


# ---------------------------------------------------------------------------
# ModelBacktest
# ---------------------------------------------------------------------------


class ModelBacktest(SQLModel, table=True):
    """Result of running a backtest against an InvestmentModel."""

    __tablename__ = "model_backtest"

    id: Optional[int] = Field(default=None, primary_key=True)
    model_id: int = Field(foreign_key="investment_model.id", index=True)
    start_date: date
    end_date: date
    total_return: float
    sharpe: float
    max_drawdown: float
    volatility: float
    equity_curve: str = Field(default="[]")  # JSON list of floats
    created_at: datetime = Field(default_factory=datetime.utcnow)

    model: Optional[InvestmentModel] = Relationship(back_populates="backtests")

    def get_equity_curve(self) -> list:
        """Return equity curve as a Python list."""
        return json.loads(self.equity_curve)

    def set_equity_curve(self, curve: list) -> None:
        """Store equity curve as JSON."""
        self.equity_curve = json.dumps(curve)


# ---------------------------------------------------------------------------
# ThemeBasket
# ---------------------------------------------------------------------------


class ThemeBasket(SQLModel, table=True):
    """A thematic collection of tickers (e.g., nuclear energy)."""

    __tablename__ = "theme_basket"

    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(index=True)
    tickers: str = Field(default="[]")  # JSON list of ticker strings
    description: Optional[str] = Field(default=None)
    created_at: datetime = Field(default_factory=datetime.utcnow)

    def get_tickers(self) -> list[str]:
        """Return tickers as a Python list."""
        return json.loads(self.tickers)

    def set_tickers(self, tickers: list[str]) -> None:
        """Store tickers as JSON."""
        self.tickers = json.dumps(tickers)


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

_engine = None


def get_engine():
    """Return (and lazily create) the SQLAlchemy engine."""
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_engine(settings.database_url, echo=False)
    return _engine


def create_db_and_tables() -> None:
    """Create all tables if they do not already exist."""
    SQLModel.metadata.create_all(get_engine())


def get_session() -> Session:
    """Return a new database session. Caller is responsible for closing it."""
    return Session(get_engine())

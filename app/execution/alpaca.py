"""Alpaca paper trading executor."""

from __future__ import annotations

import logging
from typing import Any, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class AlpacaExecutor:
    """Wraps the Alpaca TradingClient for paper trading operations.

    All methods log errors and return sensible defaults rather than
    raising, so the dashboard remains functional even when the Alpaca
    connection is down.
    """

    def __init__(self, settings: Any) -> None:
        """Initialise the executor with application settings.

        Args:
            settings: Application settings with Alpaca credentials.
        """
        self.settings = settings
        self._client: Optional[Any] = None
        self._init_client()

    def _init_client(self) -> None:
        """Attempt to create the Alpaca TradingClient."""
        try:
            from alpaca.trading.client import TradingClient

            self._client = TradingClient(
                api_key=self.settings.alpaca_api_key,
                secret_key=self.settings.alpaca_secret_key,
                paper=True,
            )
            logger.info("Alpaca TradingClient initialised (paper=True).")
        except Exception as exc:
            logger.warning("Could not create Alpaca TradingClient: %s", exc)

    # ------------------------------------------------------------------
    # Account
    # ------------------------------------------------------------------

    def get_account(self) -> dict[str, Any]:
        """Return account information.

        Returns:
            Dict with account fields or an error dict.
        """
        if self._client is None:
            return {"error": "Alpaca client not initialised."}
        try:
            account = self._client.get_account()
            return {
                "id": account.id,
                "status": account.status,
                "currency": account.currency,
                "cash": float(account.cash),
                "portfolio_value": float(account.portfolio_value),
                "buying_power": float(account.buying_power),
                "equity": float(account.equity),
                "last_equity": float(account.last_equity),
                "long_market_value": float(account.long_market_value),
                "short_market_value": float(account.short_market_value),
                "initial_margin": float(account.initial_margin),
                "maintenance_margin": float(account.maintenance_margin),
                "daytrade_count": account.daytrade_count,
                "pattern_day_trader": account.pattern_day_trader,
            }
        except Exception as exc:
            logger.error("get_account failed: %s", exc)
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # Positions
    # ------------------------------------------------------------------

    def get_positions(self) -> list[dict[str, Any]]:
        """Return all current open positions.

        Returns:
            List of position dicts.
        """
        if self._client is None:
            return []
        try:
            positions = self._client.get_all_positions()
            return [
                {
                    "symbol": p.symbol,
                    "qty": float(p.qty),
                    "avg_entry_price": float(p.avg_entry_price),
                    "current_price": float(p.current_price) if p.current_price else None,
                    "market_value": float(p.market_value) if p.market_value else None,
                    "unrealized_pl": float(p.unrealized_pl) if p.unrealized_pl else None,
                    "unrealized_plpc": float(p.unrealized_plpc) if p.unrealized_plpc else None,
                    "side": str(p.side),
                }
                for p in positions
            ]
        except Exception as exc:
            logger.error("get_positions failed: %s", exc)
            return []

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------

    def place_order(
        self,
        ticker: str,
        qty: float,
        side: str,
        order_type: str = "market",
    ) -> dict[str, Any]:
        """Place a paper trading order.

        Args:
            ticker: Ticker symbol.
            qty: Number of shares.
            side: 'buy' or 'sell'.
            order_type: 'market' or 'limit' (limit not yet implemented).

        Returns:
            Dict with order details or error.
        """
        if self._client is None:
            return {"error": "Alpaca client not initialised."}
        try:
            from alpaca.trading.enums import OrderSide, TimeInForce
            from alpaca.trading.requests import MarketOrderRequest

            order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
            request = MarketOrderRequest(
                symbol=ticker,
                qty=qty,
                side=order_side,
                time_in_force=TimeInForce.DAY,
            )
            order = self._client.submit_order(request)
            return {
                "id": str(order.id),
                "symbol": order.symbol,
                "qty": float(order.qty),
                "side": str(order.side),
                "type": str(order.type),
                "status": str(order.status),
                "created_at": str(order.created_at),
            }
        except Exception as exc:
            logger.error("place_order failed for %s: %s", ticker, exc)
            return {"error": str(exc)}

    def close_position(self, ticker: str) -> dict[str, Any]:
        """Close an open position.

        Args:
            ticker: Ticker symbol to close.

        Returns:
            Dict with order details or error.
        """
        if self._client is None:
            return {"error": "Alpaca client not initialised."}
        try:
            order = self._client.close_position(ticker)
            return {
                "id": str(order.id),
                "symbol": order.symbol,
                "qty": float(order.qty),
                "side": str(order.side),
                "status": str(order.status),
            }
        except Exception as exc:
            logger.error("close_position failed for %s: %s", ticker, exc)
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # Portfolio history
    # ------------------------------------------------------------------

    def get_portfolio_history(self) -> pd.DataFrame:
        """Return historical portfolio equity as a DataFrame.

        Returns:
            DataFrame with columns [timestamp, equity, profit_loss, profit_loss_pct].
        """
        if self._client is None:
            return pd.DataFrame(columns=["timestamp", "equity", "profit_loss", "profit_loss_pct"])
        try:
            history = self._client.get_portfolio_history(
                timeframe="1D",
                period="1M",
            )
            df = pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(history.timestamp, unit="s"),
                    "equity": [float(e) for e in history.equity],
                    "profit_loss": [float(p) for p in history.profit_loss],
                    "profit_loss_pct": [float(p) for p in history.profit_loss_pct],
                }
            )
            return df
        except Exception as exc:
            logger.error("get_portfolio_history failed: %s", exc)
            return pd.DataFrame(columns=["timestamp", "equity", "profit_loss", "profit_loss_pct"])

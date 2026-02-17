"""Market data provider with Alpaca primary and yfinance fallback."""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from typing import Any, Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


class DataProvider:
    """Provides historical and current market data.

    Uses Alpaca's StockHistoricalDataClient as the primary source and
    falls back to yfinance when Alpaca is unavailable or returns no data.
    """

    def __init__(self, settings: Any) -> None:
        """Initialise the provider with application settings.

        Args:
            settings: Application settings containing Alpaca credentials.
        """
        self.settings = settings
        self._alpaca_client: Optional[Any] = None
        self._init_alpaca()

    def _init_alpaca(self) -> None:
        """Attempt to initialise the Alpaca historical data client."""
        try:
            from alpaca.data.historical import StockHistoricalDataClient

            self._alpaca_client = StockHistoricalDataClient(
                api_key=self.settings.alpaca_api_key,
                secret_key=self.settings.alpaca_secret_key,
            )
            logger.info("Alpaca StockHistoricalDataClient initialised.")
        except Exception as exc:
            logger.warning("Could not init Alpaca client: %s — will use yfinance only.", exc)

    # ------------------------------------------------------------------
    # Historical prices
    # ------------------------------------------------------------------

    def get_historical_prices(
        self,
        tickers: list[str],
        start: date,
        end: date,
        timeframe: str = "1Day",
    ) -> dict[str, pd.DataFrame]:
        """Fetch OHLCV data for a list of tickers over a date range.

        Tries Alpaca first; falls back to yfinance on any error.

        Args:
            tickers: List of ticker symbols.
            start: Start date (inclusive).
            end: End date (inclusive).
            timeframe: Bar timeframe string (default "1Day").

        Returns:
            Dict mapping ticker -> DataFrame with columns [open, high, low, close, volume].
        """
        if self._alpaca_client is not None:
            try:
                return self._get_alpaca_prices(tickers, start, end, timeframe)
            except Exception as exc:
                logger.warning("Alpaca fetch failed (%s), falling back to yfinance.", exc)

        return self._get_yfinance_prices(tickers, start, end)

    def _get_alpaca_prices(
        self,
        tickers: list[str],
        start: date,
        end: date,
        timeframe: str,
    ) -> dict[str, pd.DataFrame]:
        """Fetch prices from Alpaca.

        Args:
            tickers: Ticker symbols.
            start: Start date.
            end: End date.
            timeframe: Alpaca timeframe string.

        Returns:
            Dict of ticker -> OHLCV DataFrame.
        """
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        tf_map = {
            "1Day": TimeFrame(1, TimeFrameUnit.Day),
            "1Hour": TimeFrame(1, TimeFrameUnit.Hour),
            "1Min": TimeFrame(1, TimeFrameUnit.Minute),
        }
        tf = tf_map.get(timeframe, TimeFrame(1, TimeFrameUnit.Day))

        request = StockBarsRequest(
            symbol_or_symbols=tickers,
            timeframe=tf,
            start=datetime.combine(start, datetime.min.time()).replace(tzinfo=timezone.utc),
            end=datetime.combine(end, datetime.min.time()).replace(tzinfo=timezone.utc),
        )
        bars = self._alpaca_client.get_stock_bars(request)

        result: dict[str, pd.DataFrame] = {}
        for ticker in tickers:
            try:
                df = bars[ticker].df.copy()
                df.index = pd.to_datetime(df.index).tz_localize(None)
                df.columns = [c.lower() for c in df.columns]
                result[ticker] = df[["open", "high", "low", "close", "volume"]]
            except (KeyError, AttributeError):
                logger.warning("No Alpaca data for %s, will use yfinance fallback.", ticker)
                result[ticker] = self._get_yfinance_prices([ticker], start, end).get(
                    ticker, pd.DataFrame()
                )
        return result

    def _get_yfinance_prices(
        self,
        tickers: list[str],
        start: date,
        end: date,
    ) -> dict[str, pd.DataFrame]:
        """Fetch prices from yfinance.

        Args:
            tickers: Ticker symbols.
            start: Start date.
            end: End date.

        Returns:
            Dict of ticker -> OHLCV DataFrame.
        """
        result: dict[str, pd.DataFrame] = {}
        for ticker in tickers:
            try:
                raw = yf.download(
                    ticker,
                    start=start.isoformat(),
                    end=end.isoformat(),
                    progress=False,
                    auto_adjust=True,
                )
                if raw.empty:
                    logger.warning("yfinance returned empty data for %s.", ticker)
                    result[ticker] = pd.DataFrame()
                    continue
                raw.columns = [c.lower() for c in raw.columns]
                raw.index = pd.to_datetime(raw.index).tz_localize(None)
                result[ticker] = raw[["open", "high", "low", "close", "volume"]]
            except Exception as exc:
                logger.error("yfinance error for %s: %s", ticker, exc)
                result[ticker] = pd.DataFrame()
        return result

    # ------------------------------------------------------------------
    # Current prices
    # ------------------------------------------------------------------

    def get_current_prices(self, tickers: list[str]) -> dict[str, float]:
        """Return the latest available closing price for each ticker.

        Args:
            tickers: List of ticker symbols.

        Returns:
            Dict mapping ticker -> latest price (float).
        """
        prices: dict[str, float] = {}
        for ticker in tickers:
            try:
                info = yf.Ticker(ticker).fast_info
                price = float(info.last_price or info.previous_close or 0.0)
                prices[ticker] = price
            except Exception as exc:
                logger.warning("Could not get current price for %s: %s", ticker, exc)
                prices[ticker] = 0.0
        return prices

    # ------------------------------------------------------------------
    # Sector lookup
    # ------------------------------------------------------------------

    def get_sector(self, ticker: str) -> str:
        """Return the sector for a given ticker using yfinance.

        Args:
            ticker: Ticker symbol.

        Returns:
            Sector string, or "Unknown" if not available.
        """
        try:
            info = yf.Ticker(ticker).info
            return str(info.get("sector") or "Unknown")
        except Exception as exc:
            logger.warning("Could not get sector for %s: %s", ticker, exc)
            return "Unknown"

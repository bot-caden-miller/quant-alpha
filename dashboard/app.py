"""quant-alpha Streamlit dashboard.

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import httpx
except ImportError:
    httpx = None  # type: ignore

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="quant-alpha",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def api_get(path: str, params: dict | None = None) -> Any:
    """Make a GET request to the API.

    Args:
        path: API path (without base URL).
        params: Optional query parameters.

    Returns:
        Parsed JSON response or None on error.
    """
    if httpx is None:
        st.error("httpx not installed. Run: pip install httpx")
        return None
    try:
        response = httpx.get(f"{API_BASE}{path}", params=params, timeout=30)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        st.error(f"API error: {exc}")
        return None


def api_post(path: str, data: dict | None = None, files: dict | None = None) -> Any:
    """Make a POST request to the API.

    Args:
        path: API path (without base URL).
        data: JSON body (mutually exclusive with files).
        files: Multipart files dict.

    Returns:
        Parsed JSON response or None on error.
    """
    if httpx is None:
        st.error("httpx not installed.")
        return None
    try:
        if files:
            response = httpx.post(f"{API_BASE}{path}", files=files, data=data or {}, timeout=60)
        else:
            response = httpx.post(f"{API_BASE}{path}", json=data or {}, timeout=60)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        st.error(f"API error: {exc}")
        return None


def fmt_pct(val: float) -> str:
    """Format a float as a percentage string."""
    return f"{val * 100:.2f}%"


def fmt_dollar(val: float) -> str:
    """Format a float as a dollar amount."""
    return f"${val:,.2f}"


def metric_card(label: str, value: str, delta: str | None = None) -> None:
    """Render a simple metric using st.metric."""
    st.metric(label=label, value=value, delta=delta)


# ---------------------------------------------------------------------------
# Tab definitions
# ---------------------------------------------------------------------------

TABS = [
    "📂 Portfolio Import",
    "🧪 Model Studio",
    "📊 Backtest",
    "⚖️ Comparison",
    "💡 Advice",
    "🏦 Paper Trading",
]


def main() -> None:
    """Render the full dashboard."""
    st.title("📈 quant-alpha")
    st.caption("AI-powered stock research, backtesting, and paper trading")

    tabs = st.tabs(TABS)

    with tabs[0]:
        render_portfolio_import()
    with tabs[1]:
        render_model_studio()
    with tabs[2]:
        render_backtest()
    with tabs[3]:
        render_comparison()
    with tabs[4]:
        render_advice()
    with tabs[5]:
        render_paper_trading()


# ---------------------------------------------------------------------------
# Tab: Portfolio Import
# ---------------------------------------------------------------------------


def render_portfolio_import() -> None:
    """Portfolio import tab."""
    st.header("Portfolio Import")
    st.write(
        "Upload a CSV with columns: `ticker`, `quantity`, `average_price`, `entry_date` "
        "(optional: `sector`, `notes`)"
    )

    col1, col2 = st.columns([3, 1])
    with col1:
        uploaded_file = st.file_uploader("Upload Portfolio CSV", type=["csv"])
    with col2:
        portfolio_name = st.text_input("Portfolio Name", value="My Portfolio")

    if uploaded_file is not None:
        if st.button("Import Portfolio", type="primary"):
            with st.spinner("Importing..."):
                result = api_post(
                    "/portfolio/import-csv",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")},
                    data={"portfolio_name": portfolio_name},
                )
            if result:
                st.success(
                    f"Imported {result.get('positions_imported', 0)} positions. "
                    f"Portfolio ID: {result.get('portfolio_id')}"
                )
                st.session_state["portfolio_id"] = result.get("portfolio_id")

    # Show existing portfolio if loaded
    portfolio_id = st.session_state.get("portfolio_id")
    if portfolio_id:
        st.subheader(f"Portfolio #{portfolio_id}")
        with st.spinner("Loading portfolio..."):
            portfolio = api_get(f"/portfolio/{portfolio_id}")
        if portfolio:
            st.metric("Total Value", fmt_dollar(portfolio.get("total_value", 0)))
            positions = portfolio.get("positions", [])
            if positions:
                df = pd.DataFrame(positions)
                display_cols = [
                    c
                    for c in ["ticker", "quantity", "avg_price", "current_price", "unrealized_pnl", "sector"]
                    if c in df.columns
                ]
                st.dataframe(df[display_cols], use_container_width=True)

                # Equity curve
                with st.spinner("Loading equity curve..."):
                    curve_data = api_get(f"/portfolio/{portfolio_id}/equity-curve")
                if curve_data and curve_data.get("dates"):
                    eq = pd.Series(
                        curve_data["values"],
                        index=pd.to_datetime(curve_data["dates"]),
                    )
                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(x=eq.index, y=eq.values, mode="lines", name="Portfolio Value")
                    )
                    fig.update_layout(
                        title="Portfolio Equity Curve",
                        xaxis_title="Date",
                        yaxis_title="Value ($)",
                        template="plotly_white",
                    )
                    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Tab: Model Studio
# ---------------------------------------------------------------------------


def render_model_studio() -> None:
    """Model studio tab."""
    st.header("Model Studio")
    st.write("Configure a temperature-driven investment model and generate portfolio allocations.")

    col1, col2 = st.columns(2)
    with col1:
        temperature = st.slider(
            "Temperature (risk tolerance)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="0 = conservative, 1 = speculative",
        )
        if temperature <= 0.3:
            st.info("🔵 Conservative — large-cap quality stocks")
        elif temperature <= 0.7:
            st.warning("🟡 Balanced growth — moderate risk")
        else:
            st.error("🔴 Speculative — high volatility tolerance")

    with col2:
        default_tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "JPM", "V"]
        tickers_input = st.text_input(
            "Tickers (comma-separated)",
            value=",".join(default_tickers),
        )
        model_name = st.text_input("Model Name", value=f"alpha-t{temperature:.2f}")

    if st.button("🧬 Generate Model", type="primary"):
        tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
        with st.spinner("Building model..."):
            result = api_post(
                "/models/create",
                data={
                    "name": model_name,
                    "temperature": temperature,
                    "tickers": tickers,
                    "lookback_days": 365,
                },
            )
        if result:
            st.success(f"Model created: ID={result.get('model_id')}, Name={result.get('name')}")
            st.session_state["model_id"] = result.get("model_id")

    # Show model if loaded
    model_id = st.session_state.get("model_id")
    if model_id:
        with st.spinner("Loading model..."):
            model = api_get(f"/models/{model_id}")
        if model:
            params = model.get("parameters", {})
            weights = params.get("weights", {})
            if weights:
                from app.visualization.charts import ChartBuilder

                fig = ChartBuilder.allocation_pie(weights, title=f"Allocation — {model.get('name')}")
                st.plotly_chart(fig, use_container_width=True)

            st.subheader("Model Parameters")
            perf = model.get("performance_summary", {})
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Return", fmt_pct(perf.get("total_return", 0)))
            col2.metric("Sharpe", f"{perf.get('sharpe', 0):.2f}")
            col3.metric("Max Drawdown", fmt_pct(perf.get("max_drawdown", 0)))
            col4.metric("Volatility", fmt_pct(perf.get("volatility", 0)))


# ---------------------------------------------------------------------------
# Tab: Backtest
# ---------------------------------------------------------------------------


def render_backtest() -> None:
    """Backtest tab."""
    st.header("Backtest")
    st.write("Run a historical backtest for a stored model.")

    col1, col2, col3 = st.columns(3)
    with col1:
        model_id = st.number_input(
            "Model ID",
            min_value=1,
            step=1,
            value=int(st.session_state.get("model_id", 1)),
        )
    with col2:
        start_date = st.date_input("Start Date", value=date.today() - timedelta(days=730))
    with col3:
        end_date = st.date_input("End Date", value=date.today())

    initial_capital = st.number_input(
        "Initial Capital ($)", min_value=1000.0, value=100_000.0, step=1000.0
    )

    if st.button("▶️ Run Backtest", type="primary"):
        with st.spinner("Running backtest..."):
            result = api_post(
                "/backtests/run",
                data={
                    "model_id": int(model_id),
                    "start_date": str(start_date),
                    "end_date": str(end_date),
                    "initial_capital": initial_capital,
                },
            )
        if result:
            st.session_state["backtest_id"] = result.get("backtest_id")
            st.success(f"Backtest #{result.get('backtest_id')} complete!")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Return", fmt_pct(result.get("total_return", 0)))
            col2.metric("Sharpe", f"{result.get('sharpe', 0):.2f}")
            col3.metric("Max Drawdown", fmt_pct(result.get("max_drawdown", 0)))
            col4.metric("Volatility", fmt_pct(result.get("volatility", 0)))

    # Show historical backtests
    bt_id = st.session_state.get("backtest_id")
    if bt_id:
        with st.spinner("Loading backtest detail..."):
            bt = api_get(f"/backtests/{bt_id}")
        if bt and bt.get("equity_curve"):
            eq = pd.Series(bt["equity_curve"])
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(x=list(range(len(eq))), y=eq.values, mode="lines", name="Equity")
            )
            fig.update_layout(
                title="Backtest Equity Curve",
                xaxis_title="Trading Days",
                yaxis_title="Portfolio Value ($)",
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)

            # Metrics table
            metrics_df = pd.DataFrame(
                [
                    {
                        "Metric": "Total Return",
                        "Value": fmt_pct(bt.get("total_return", 0)),
                    },
                    {"Metric": "Sharpe Ratio", "Value": f"{bt.get('sharpe', 0):.4f}"},
                    {"Metric": "Max Drawdown", "Value": fmt_pct(bt.get("max_drawdown", 0))},
                    {"Metric": "Volatility", "Value": fmt_pct(bt.get("volatility", 0))},
                    {"Metric": "Start Date", "Value": bt.get("start_date", "")},
                    {"Metric": "End Date", "Value": bt.get("end_date", "")},
                ]
            )
            st.table(metrics_df)


# ---------------------------------------------------------------------------
# Tab: Comparison
# ---------------------------------------------------------------------------


def render_comparison() -> None:
    """Portfolio comparison tab."""
    st.header("Comparison: User vs AI Portfolio")

    col1, col2 = st.columns(2)
    with col1:
        user_portfolio_id = st.number_input(
            "User Portfolio ID",
            min_value=1,
            step=1,
            value=int(st.session_state.get("portfolio_id", 1)),
        )
    with col2:
        ai_temperature = st.slider("AI Temperature", 0.0, 1.0, 0.5, 0.05)

    tickers_input = st.text_input(
        "AI Tickers (comma-separated)",
        value="AAPL,MSFT,GOOGL,AMZN,NVDA,META,JPM,V",
    )

    if st.button("⚖️ Run Comparison", type="primary"):
        tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
        with st.spinner("Generating advice for comparison..."):
            advice = api_post(
                "/advice/generate",
                data={
                    "temperature": ai_temperature,
                    "tickers": tickers,
                    "user_portfolio_id": int(user_portfolio_id),
                },
            )
        if advice:
            comparison = advice.get("comparison_to_user", {})
            if comparison:
                col1, col2, col3 = st.columns(3)
                outperf = comparison.get("ai_outperformance", False)
                col1.metric(
                    "AI Outperforms",
                    "✅ Yes" if outperf else "❌ No",
                )
                col2.metric(
                    "Return Difference",
                    fmt_pct(comparison.get("expected_return_diff", 0)),
                )
                col3.metric(
                    "Volatility Difference",
                    fmt_pct(comparison.get("volatility_diff", 0)),
                )

            # Allocation pie
            weights = advice.get("suggested_allocation", {})
            if weights:
                from app.visualization.charts import ChartBuilder

                fig = ChartBuilder.allocation_pie(weights, title="AI Portfolio Allocation")
                st.plotly_chart(fig, use_container_width=True)

            st.subheader("AI Portfolio Details")
            st.json(advice)


# ---------------------------------------------------------------------------
# Tab: Advice
# ---------------------------------------------------------------------------


def render_advice() -> None:
    """Advice tab."""
    st.header("Investment Advice")
    st.write("Generate structured AI-driven investment advice.")

    col1, col2 = st.columns(2)
    with col1:
        temperature = st.slider("Temperature", 0.0, 1.0, 0.65, 0.05, key="advice_temp")
        portfolio_id = st.number_input(
            "User Portfolio ID (optional, 0 to skip)",
            min_value=0,
            step=1,
            value=0,
            key="advice_port",
        )
    with col2:
        tickers_input = st.text_input(
            "Tickers",
            value="AAPL,MSFT,GOOGL,AMZN,NVDA,META",
            key="advice_tickers",
        )

    if st.button("💡 Generate Advice", type="primary"):
        tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
        with st.spinner("Generating advice..."):
            advice = api_post(
                "/advice/generate",
                data={
                    "temperature": temperature,
                    "tickers": tickers,
                    "user_portfolio_id": int(portfolio_id) if portfolio_id > 0 else None,
                },
            )
        if advice:
            # Summary cards
            col1, col2, col3 = st.columns(3)
            col1.metric("Risk Profile", advice.get("risk_profile", ""))
            col2.metric("Market Regime", advice.get("market_regime", "").upper())
            col3.metric(
                "Confidence Score",
                f"{advice.get('confidence_score', 0) * 100:.0f}%",
            )

            # Allocation
            st.subheader("Suggested Allocation")
            weights = advice.get("suggested_allocation", {})
            if weights:
                from app.visualization.charts import ChartBuilder

                fig = ChartBuilder.allocation_pie(weights, title="Suggested Allocation")
                st.plotly_chart(fig, use_container_width=True)

            # Warnings
            warnings = advice.get("warnings", [])
            if warnings:
                for w in warnings:
                    st.warning(w)

            # Full JSON
            with st.expander("Full Advice JSON"):
                st.json(advice)


# ---------------------------------------------------------------------------
# Tab: Paper Trading
# ---------------------------------------------------------------------------


def render_paper_trading() -> None:
    """Paper trading tab."""
    st.header("Paper Trading (Alpaca)")
    st.write("Place and manage paper trades via Alpaca.")

    # Account info
    with st.spinner("Loading account..."):
        account = api_get("/advice/generate")  # placeholder — use direct SDK

    st.subheader("Place Order")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        order_ticker = st.text_input("Ticker", value="AAPL", key="pt_ticker")
    with col2:
        order_qty = st.number_input("Quantity", min_value=1, value=1, key="pt_qty")
    with col3:
        order_side = st.selectbox("Side", ["buy", "sell"], key="pt_side")
    with col4:
        st.write("")
        st.write("")
        if st.button("📤 Place Order", type="primary"):
            # Direct Alpaca API via executor
            try:
                from app.config.settings import get_settings
                from app.execution.alpaca import AlpacaExecutor

                executor = AlpacaExecutor(get_settings())
                result = executor.place_order(
                    ticker=order_ticker.upper(),
                    qty=float(order_qty),
                    side=order_side,
                )
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success(f"Order placed: {result}")
            except Exception as exc:
                st.error(f"Order failed: {exc}")

    # Positions table
    st.subheader("Current Positions")
    try:
        from app.config.settings import get_settings
        from app.execution.alpaca import AlpacaExecutor

        executor = AlpacaExecutor(get_settings())
        positions = executor.get_positions()
        if positions:
            df = pd.DataFrame(positions)
            st.dataframe(df, use_container_width=True)

            st.subheader("Close Position")
            close_ticker = st.selectbox(
                "Select ticker to close",
                options=[p["symbol"] for p in positions],
            )
            if st.button("🔴 Close Position", type="secondary"):
                result = executor.close_position(close_ticker)
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success(f"Position closed: {result}")
        else:
            st.info("No open positions (or Alpaca credentials not configured).")
    except Exception as exc:
        st.warning(f"Could not load positions: {exc}")

    # Portfolio history
    st.subheader("Portfolio History (30 days)")
    try:
        from app.config.settings import get_settings
        from app.execution.alpaca import AlpacaExecutor

        executor = AlpacaExecutor(get_settings())
        history_df = executor.get_portfolio_history()
        if not history_df.empty:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=history_df["timestamp"],
                    y=history_df["equity"],
                    mode="lines",
                    name="Account Equity",
                )
            )
            fig.update_layout(
                title="Alpaca Account Equity",
                xaxis_title="Date",
                yaxis_title="Equity ($)",
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No portfolio history available.")
    except Exception as exc:
        st.warning(f"Could not load portfolio history: {exc}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
else:
    main()

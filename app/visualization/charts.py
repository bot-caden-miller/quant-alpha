"""Chart builders using Plotly for equity curves, drawdowns, and allocations."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


class ChartBuilder:
    """Factory for Plotly figures used in the quant-alpha dashboard.

    All methods return serialisable go.Figure objects that can be sent via
    JSON (e.g., fig.to_json()) or rendered in Streamlit / Dash.
    """

    # ------------------------------------------------------------------
    # Equity curves
    # ------------------------------------------------------------------

    @staticmethod
    def equity_curve_comparison(
        user_curve: pd.Series,
        ai_curve: pd.Series,
        title: str = "Portfolio Equity Comparison",
    ) -> go.Figure:
        """Overlay user and AI equity curves on the same chart.

        Args:
            user_curve: User portfolio equity time series.
            ai_curve: AI portfolio equity time series.
            title: Chart title.

        Returns:
            Plotly Figure.
        """
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=user_curve.index,
                y=user_curve.values,
                mode="lines",
                name="User Portfolio",
                line=dict(color="#636EFA", width=2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ai_curve.index,
                y=ai_curve.values,
                mode="lines",
                name="AI Portfolio",
                line=dict(color="#EF553B", width=2),
            )
        )
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Portfolio Value ($)",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            template="plotly_white",
        )
        return fig

    # ------------------------------------------------------------------
    # Drawdown
    # ------------------------------------------------------------------

    @staticmethod
    def drawdown_chart(
        equity_curve: pd.Series,
        title: str = "Drawdown",
    ) -> go.Figure:
        """Plot the rolling drawdown from peak for a single equity curve.

        Args:
            equity_curve: Portfolio value time series.
            title: Chart title.

        Returns:
            Plotly Figure with a filled area below zero.
        """
        rolling_max = equity_curve.cummax()
        drawdown = (equity_curve - rolling_max) / rolling_max * 100.0

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=drawdown.index,
                y=drawdown.values,
                mode="lines",
                name="Drawdown (%)",
                fill="tozeroy",
                line=dict(color="#EF553B", width=1.5),
                fillcolor="rgba(239,85,59,0.2)",
            )
        )
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Drawdown (%)",
            template="plotly_white",
            yaxis=dict(tickformat=".1f"),
        )
        return fig

    # ------------------------------------------------------------------
    # Allocation pie
    # ------------------------------------------------------------------

    @staticmethod
    def allocation_pie(
        weights_dict: dict[str, float],
        title: str = "Portfolio Allocation",
    ) -> go.Figure:
        """Render portfolio weights as a donut / pie chart.

        Args:
            weights_dict: Dict of {ticker: weight}.
            title: Chart title.

        Returns:
            Plotly Figure.
        """
        labels = list(weights_dict.keys())
        values = [w * 100.0 for w in weights_dict.values()]

        fig = go.Figure(
            data=[
                go.Pie(
                    labels=labels,
                    values=values,
                    hole=0.4,
                    textinfo="label+percent",
                    hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
                )
            ]
        )
        fig.update_layout(title=title, template="plotly_white")
        return fig

    # ------------------------------------------------------------------
    # Sector exposure bar
    # ------------------------------------------------------------------

    @staticmethod
    def sector_exposure_bar(
        sector_dict_user: dict[str, float],
        sector_dict_ai: dict[str, float],
        title: str = "Sector Exposure",
    ) -> go.Figure:
        """Side-by-side bar chart comparing sector weights.

        Args:
            sector_dict_user: User portfolio sector weights.
            sector_dict_ai: AI portfolio sector weights.
            title: Chart title.

        Returns:
            Plotly Figure with grouped bars.
        """
        all_sectors = sorted(set(sector_dict_user) | set(sector_dict_ai))
        user_vals = [sector_dict_user.get(s, 0.0) * 100.0 for s in all_sectors]
        ai_vals = [sector_dict_ai.get(s, 0.0) * 100.0 for s in all_sectors]

        fig = go.Figure()
        fig.add_trace(
            go.Bar(name="User Portfolio", x=all_sectors, y=user_vals, marker_color="#636EFA")
        )
        fig.add_trace(go.Bar(name="AI Portfolio", x=all_sectors, y=ai_vals, marker_color="#EF553B"))
        fig.update_layout(
            title=title,
            xaxis_title="Sector",
            yaxis_title="Weight (%)",
            barmode="group",
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        return fig

    # ------------------------------------------------------------------
    # Position table
    # ------------------------------------------------------------------

    @staticmethod
    def position_table(
        position_df: pd.DataFrame,
        title: str = "Position Comparison",
    ) -> go.Figure:
        """Render a DataFrame as a Plotly table.

        Args:
            position_df: DataFrame with position data (any columns).
            title: Chart title.

        Returns:
            Plotly Figure (table).
        """
        columns = list(position_df.columns)
        cell_values = [position_df[col].tolist() for col in columns]
        header_values = [f"<b>{c}</b>" for c in columns]

        fig = go.Figure(
            data=[
                go.Table(
                    header=dict(
                        values=header_values,
                        fill_color="#2C3E50",
                        font=dict(color="white", size=12),
                        align="left",
                    ),
                    cells=dict(
                        values=cell_values,
                        fill_color=[["#ECF0F1", "#FDFEFE"] * (len(position_df) // 2 + 1)],
                        align="left",
                        height=28,
                    ),
                )
            ]
        )
        fig.update_layout(title=title, template="plotly_white")
        return fig

    # ------------------------------------------------------------------
    # Trade markers
    # ------------------------------------------------------------------

    @staticmethod
    def trade_markers(
        equity_curve: pd.Series,
        trade_log: pd.DataFrame,
        title: str = "Equity Curve with Trade Markers",
    ) -> go.Figure:
        """Plot equity curve with buy/sell markers overlaid.

        Args:
            equity_curve: Portfolio equity time series.
            trade_log: DataFrame with columns [entry_date, exit_date, ticker, return].
            title: Chart title.

        Returns:
            Plotly Figure.
        """
        fig = go.Figure()

        # Equity line
        fig.add_trace(
            go.Scatter(
                x=equity_curve.index,
                y=equity_curve.values,
                mode="lines",
                name="Equity",
                line=dict(color="#636EFA", width=2),
            )
        )

        if not trade_log.empty:
            # Entry markers
            entry_dates = pd.to_datetime(trade_log["entry_date"].dropna())
            entry_vals = [
                float(equity_curve.asof(d)) if d in equity_curve.index else None
                for d in entry_dates
            ]
            fig.add_trace(
                go.Scatter(
                    x=entry_dates,
                    y=entry_vals,
                    mode="markers",
                    name="Entry",
                    marker=dict(symbol="triangle-up", size=10, color="#00CC96"),
                )
            )

            # Exit markers
            exit_dates = pd.to_datetime(trade_log["exit_date"].dropna())
            exit_vals = [
                float(equity_curve.asof(d)) if d in equity_curve.index else None
                for d in exit_dates
            ]
            fig.add_trace(
                go.Scatter(
                    x=exit_dates,
                    y=exit_vals,
                    mode="markers",
                    name="Exit",
                    marker=dict(symbol="triangle-down", size=10, color="#EF553B"),
                )
            )

        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Portfolio Value ($)",
            hovermode="x unified",
            template="plotly_white",
        )
        return fig

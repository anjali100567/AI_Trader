from pathlib import Path
import sys
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from dashboard.data import (
    compute_overview_metrics,
    get_champion,
    get_decisions,
    get_portfolio_daily,
    get_transactions,
)
from dashboard.ui import apply_dark_styles, dark_plotly_layout, render_footer

st.set_page_config(page_title="AI Trader — Overview", page_icon="📈", layout="wide")
apply_dark_styles()

st.title("AI Trader — Nifty 50 Paper Trading Overview")

pf_df = get_portfolio_daily()
dec_df = get_decisions()
tx_df = get_transactions()
champ = get_champion()

metrics = compute_overview_metrics(pf_df, tx_df, dec_df)

# Top KPI cards (2 rows of 3 for wide, untruncated values)
r1c1, r1c2, r1c3 = st.columns(3)
r1c1.metric(
    "Total P&L",
    f"₹{metrics['total_pnl']:+,.2f}",
    delta=f"{metrics['total_return']:+.2%}",
)
r1c2.metric(
    "Win Rate",
    f"{metrics['win_rate']:.1%}" if metrics["win_rate"] is not None else "N/A",
)
r1c3.metric("Max Drawdown", f"{metrics['max_drawdown']:.1%}")

r2c1, r2c2, r2c3 = st.columns(3)
r2c1.metric("Sharpe", f"{metrics['sharpe']:.2f}")
r2c2.metric("Trades Count", f"{metrics['trades_count']}")
r2c3.metric("Days in Cash", f"{metrics['days_in_cash']}")

st.caption("Includes replay period before LIVE_START_DATE. Live results start 7 Dec 2026.")

# Champion banner
st.subheader("Current Champion Model")
if champ:
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Version", champ.get("version", "Unknown"))
    mc2.metric("Train End Date", champ.get("train_end_date", "N/A"))
    champ_metrics = champ.get("metrics", {}) or {}
    ic_val = champ_metrics.get("overall_ic", champ_metrics.get("challenger_ic"))
    mc3.metric("Validation IC", f"{ic_val:.4f}" if isinstance(ic_val, (int, float)) else "N/A")
    mc4.metric("Live Start Date", config.LIVE_START_DATE)
else:
    st.warning("No champion model configured in `models/champion.json`.")

st.divider()

# Portfolio vs Nifty chart (both rebased to 100)
if pf_df.empty:
    st.info("No `portfolio_daily` records available yet.")
else:
    plot_df = pf_df.copy()
    plot_df["portfolio_100"] = 100.0 * (plot_df["total_value"].astype(float) / float(config.STARTING_CASH))
    plot_df["nifty_100"] = 100.0 * (plot_df["nifty_value"].astype(float) / float(config.STARTING_CASH))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["date"],
            y=plot_df["portfolio_100"],
            name="AI Trader (Rebased=100)",
            mode="lines+markers",
            line=dict(color="#22c55e", width=2.5),
            marker=dict(size=5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["date"],
            y=plot_df["nifty_100"],
            name="Nifty 50 (Rebased=100)",
            mode="lines",
            line=dict(color="#60a5fa", width=2, dash="dot"),
        )
    )

    min_date = str(plot_df["date"].min())
    max_date = str(plot_df["date"].max())

    if min_date < config.LIVE_START_DATE:
        replay_end = min(max_date, config.LIVE_START_DATE)
        fig.add_vrect(
            x0=min_date,
            x1=replay_end,
            fillcolor="rgba(245, 158, 11, 0.10)",
            layer="below",
            line_width=0,
            annotation_text="REPLAY",
            annotation_position="top left",
            annotation_font_color="#fbbf24",
        )

    if max_date >= config.LIVE_START_DATE:
        fig.add_vrect(
            x0=max(min_date, config.LIVE_START_DATE),
            x1=max_date,
            fillcolor="rgba(34, 197, 94, 0.10)",
            layer="below",
            line_width=0,
            annotation_text="LIVE",
            annotation_position="top left",
            annotation_font_color="#4ade80",
        )
        fig.add_vline(
            x=config.LIVE_START_DATE,
            line_dash="dash",
            line_color="#4ade80",
            line_width=1.5,
        )

    dark_plotly_layout(
        fig,
        title="Portfolio Value vs Nifty 50 Benchmark (Both Rebased to 100)",
        xaxis_title="Trading Date",
        yaxis_title="Index (Base = 100)",
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Recent Portfolio Snapshots", expanded=False):
        st.dataframe(
            pf_df.sort_values("date", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

render_footer()

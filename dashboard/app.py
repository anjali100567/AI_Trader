import plotly.graph_objects as go
import streamlit as st

import config
from dashboard.data import (
    load_daily_log,
    load_decisions,
    load_portfolio_daily,
    load_transactions,
)

st.set_page_config(page_title="AI Trader Dashboard", layout="wide")
st.title("AI Trader — Nifty 50 Paper Trading")
st.caption(f"Live start date: {config.LIVE_START_DATE} (dates before are labeled `replay`)")

pf_df = load_portfolio_daily()
dec_df = load_decisions()
tx_df = load_transactions()
log_df = load_daily_log()

if pf_df.empty:
    st.info("No portfolio snapshots recorded yet.")
else:
    latest = pf_df.iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest Date", f"{latest['date']} ({latest['mode']})")
    c2.metric("Portfolio NAV", f"₹{latest['total_value']:,.2f}")
    c3.metric("Nifty Benchmark", f"₹{latest['nifty_value']:,.2f}")
    c4.metric("Total Return", f"{(latest['total_value'] / config.STARTING_CASH) - 1:.2%}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pf_df["date"], y=pf_df["total_value"], name="Portfolio NAV"))
    fig.add_trace(go.Scatter(x=pf_df["date"], y=pf_df["nifty_value"], name="Nifty (Rebased)"))
    fig.add_vline(x=config.LIVE_START_DATE, line_dash="dash", line_color="gray")
    fig.update_layout(title="Portfolio vs Nifty Benchmark", xaxis_title="Date", yaxis_title="Value (₹)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Portfolio Daily")
    st.dataframe(pf_df, use_container_width=True)

st.subheader("Decisions")
st.dataframe(dec_df, use_container_width=True)

st.subheader("Transactions")
st.dataframe(tx_df, use_container_width=True)

if not log_df.empty:
    st.subheader("Daily Log")
    st.dataframe(log_df, use_container_width=True)

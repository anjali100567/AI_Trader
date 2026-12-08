import json
from pathlib import Path
import sys
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from dashboard.data import (
    format_outcome,
    get_day_price_context,
    get_day_top_ranked,
    get_decisions,
    get_portfolio_daily,
    get_transactions,
)
from dashboard.ui import apply_dark_styles, dark_plotly_layout, render_footer

st.set_page_config(page_title="Flow View — AI Trader", page_icon="🔎", layout="wide")
apply_dark_styles()

st.title("Daily Pipeline Flow View")

dec_df = get_decisions()
pf_df = get_portfolio_daily()
tx_df = get_transactions()

available_dates = sorted(
    set(dec_df["date"].astype(str).tolist() if not dec_df.empty else [])
    | set(pf_df["date"].astype(str).tolist() if not pf_df.empty else []),
    reverse=True,
)

if not available_dates:
    st.info("No decision or portfolio dates available yet.")
    render_footer()
    st.stop()

chosen_date = st.selectbox(
    "Select Trading Date",
    options=available_dates,
    format_func=lambda d: f"{d} ({config.get_mode_label(d)})",
)

mode = config.get_mode_label(chosen_date)
badge_cls = "badge-replay" if mode == "replay" else "badge-live"
st.markdown(f"Pipeline trace for **{chosen_date}** &nbsp;<span class='{badge_cls}'>{mode.upper()}</span>", unsafe_allow_html=True)

day_decs = dec_df[dec_df["date"].astype(str) == chosen_date].copy() if not dec_df.empty else pd.DataFrame()
day_txs = tx_df[tx_df["date"].astype(str) == chosen_date].copy() if not tx_df.empty else pd.DataFrame()
day_pf = pf_df[pf_df["date"].astype(str) == chosen_date].copy() if not pf_df.empty else pd.DataFrame()

# Step 1: Data Updated
st.subheader("1. Data Updated (Previous Close Input)")
price_ctx = get_day_price_context(chosen_date)
prev_date = price_ctx.get("prev_date")

s1c1, s1c2, s1c3, s1c4 = st.columns(4)
s1c1.metric("Previous Close Date", prev_date or "N/A")
s1c2.metric("Symbols on Prev Close", f"{price_ctx.get('symbols_prev', 0)}")
s1c3.metric("Nifty Prev Close", f"{price_ctx['nifty_prev']:,.2f}" if price_ctx.get("nifty_prev") else "N/A")
s1c4.metric("India VIX Prev Close", f"{price_ctx['vix_prev']:.2f}" if price_ctx.get("vix_prev") else "N/A")

# Model version used on that day
model_ver = None
if not day_decs.empty and "model_version" in day_decs.columns:
    model_ver = str(day_decs["model_version"].iloc[0])

ranked_df, regime_info = get_day_top_ranked(prev_date, model_ver) if prev_date else (pd.DataFrame(), {})

# Step 2: Regime Filter
st.subheader("2. Regime Filter")
if regime_info:
    vix_bad = regime_info.get("vix_above_p80", False)
    nifty_bad = not regime_info.get("nifty_above_50d", True)
    passed = not (vix_bad or nifty_bad)
    rc1, rc2, rc3 = st.columns(3)
    rc1.metric("Regime Status", "PASS" if passed else "SKIPPED")
    rc2.metric("VIX > 1y 80th Pct", f"{vix_bad} (VIX={regime_info.get('vix_level', 0):.2f})")
    rc3.metric("Nifty Above 50d MA", str(not nifty_bad))
elif not day_decs.empty:
    first_reason = str(day_decs["reasoning"].iloc[0])
    if "Regime filter" in first_reason:
        st.warning(f"SKIPPED — {first_reason}")
    else:
        st.success("PASS — Regime conditions cleared.")
else:
    st.info("No regime metadata available for this date.")

# Step 3: Top 10 Ranked Stocks with Predictions & Threshold Line
st.subheader("3. Top 10 Ranked Stocks vs Cost-Aware Threshold")
threshold = 2.0 * config.ROUND_TRIP_COST  # 0.30%

if not ranked_df.empty:
    top10 = ranked_df.head(10).copy()
    chosen_syms = set(day_decs[day_decs["action"] == "BUY"]["symbol"].astype(str)) if not day_decs.empty else set()
    top10["selected"] = top10["symbol"].isin(chosen_syms)
    top10["pred_pct"] = top10["pred_excess"] * 100.0

    colors = ["#22c55e" if sel else "#4b5563" for sel in top10["selected"]]
    fig_top = go.Figure(
        go.Bar(
            x=top10["symbol"],
            y=top10["pred_pct"],
            marker_color=colors,
            text=[f"{v:+.2f}%" for v in top10["pred_pct"]],
            textposition="outside",
            name="Predicted Excess Return (%)",
        )
    )
    fig_top.add_hline(
        y=threshold * 100.0,
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text=f"Threshold ({threshold * 100:.2f}% = 2x RT cost)",
        annotation_position="top right",
        annotation_font_color="#fbbf24",
    )
    dark_plotly_layout(
        fig_top,
        title=f"Top 10 Scored Stocks (Scored as of {prev_date} using {model_ver})",
        xaxis_title="Symbol (Green = Selected BUY)",
        yaxis_title="Predicted 1d Excess Return (%)",
    )
    st.plotly_chart(fig_top, use_container_width=True)
elif not day_decs.empty:
    st.caption(f"Model artifact `{model_ver}` not found locally; displaying stored decisions against {threshold:.2%} threshold.")
    buys = day_decs.copy()
    buys["pred_pct"] = buys["predicted_return"].astype(float) * 100.0
    fig_top = go.Figure(
        go.Bar(
            x=buys["symbol"],
            y=buys["pred_pct"],
            marker_color=["#22c55e" if a == "BUY" else "#6b7280" for a in buys["action"]],
        )
    )
    fig_top.add_hline(y=threshold * 100.0, line_dash="dash", line_color="#f59e0b")
    dark_plotly_layout(fig_top, title="Stored Predictions vs Threshold", yaxis_title="Predicted Return (%)")
    st.plotly_chart(fig_top, use_container_width=True)
else:
    st.info("No ranked predictions available for this date.")

# Step 4: Decisions Made
st.subheader("4. Decisions Made")
if day_decs.empty:
    st.info("No decisions recorded for this date.")
else:
    dec_show = day_decs[
        ["symbol", "action", "tokens", "predicted_return", "rank_pct", "model_version", "outcome", "realized_pnl", "realized_ret", "reasoning"]
    ].copy()
    dec_show["outcome"] = dec_show["outcome"].apply(format_outcome)
    st.dataframe(dec_show, use_container_width=True, hide_index=True)

# Step 5: Trades Executed
st.subheader("5. Trades Executed")
if day_txs.empty:
    st.info("No trades executed on this date (stayed in cash).")
else:
    tx_cols = ["symbol", "side", "qty", "entry_price", "exit_price", "fees", "pnl", "pnl_pct"]
    st.dataframe(day_txs[[c for c in tx_cols if c in day_txs.columns]], use_container_width=True, hide_index=True)

# Step 6: Day Result
st.subheader("6. Portfolio Result")
if day_pf.empty:
    st.info("No `portfolio_daily` snapshot recorded for this date.")
else:
    row_pf = day_pf.iloc[0]
    prior = pf_df[pf_df["date"].astype(str) < chosen_date]
    prev_nav = float(prior["total_value"].iloc[-1]) if not prior.empty else float(config.STARTING_CASH)
    curr_nav = float(row_pf["total_value"])
    day_ret = (curr_nav / prev_nav) - 1.0 if prev_nav > 0 else 0.0

    r1, r2, r3 = st.columns(3)
    r1.metric("Portfolio NAV", f"₹{curr_nav:,.2f}", delta=f"{day_ret:+.2%}")
    r2.metric("Cash", f"₹{float(row_pf['cash']):,.2f}")
    r3.metric("Nifty Benchmark (Rebased)", f"₹{float(row_pf['nifty_value']):,.2f}")

render_footer()

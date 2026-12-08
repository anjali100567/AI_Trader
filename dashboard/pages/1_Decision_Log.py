import json
from pathlib import Path
import sys
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dashboard.data import format_outcome, get_decisions
from dashboard.ui import apply_dark_styles, render_footer

st.set_page_config(page_title="Decision Log — AI Trader", page_icon="🧭", layout="wide")
apply_dark_styles()

st.title("Decision Log")

dec_df = get_decisions()

if dec_df.empty:
    st.info("No decisions recorded yet.")
    render_footer()
    st.stop()

dec_df = dec_df.copy()
dec_df["outcome_label"] = dec_df["outcome"].apply(format_outcome)
dec_df["timing"] = dec_df["late"].apply(
    lambda x: "LATE" if pd.notna(x) and int(x) == 1 else "On time"
)

# Filters
f1, f2, f3, f4 = st.columns(4)
all_dates = sorted(dec_df["date"].astype(str).unique(), reverse=True)
selected_dates = f1.multiselect("Filter by Date", options=all_dates, default=[])

all_symbols = sorted(dec_df["symbol"].astype(str).unique())
selected_symbols = f2.multiselect("Filter by Symbol", options=all_symbols, default=[])

all_actions = sorted(dec_df["action"].astype(str).unique())
selected_actions = f3.multiselect("Filter by Action", options=all_actions, default=[])

timing_filter = f4.selectbox("Timing", options=["All", "LATE", "On time"])

filtered = dec_df.copy()
if selected_dates:
    filtered = filtered[filtered["date"].astype(str).isin(selected_dates)]
if selected_symbols:
    filtered = filtered[filtered["symbol"].astype(str).isin(selected_symbols)]
if selected_actions:
    filtered = filtered[filtered["action"].astype(str).isin(selected_actions)]
if timing_filter != "All":
    filtered = filtered[filtered["timing"] == timing_filter]

st.caption(f"Showing {len(filtered)} of {len(dec_df)} decisions (newest first).")

if filtered.empty:
    st.warning("No decisions match the selected filters.")
else:
    display_df = filtered[
        [
            "date", "mode", "timing", "symbol", "action", "rank_pct",
            "predicted_return", "model_version", "outcome_label",
            "realized_pnl", "realized_ret", "reasoning",
        ]
    ].copy()
    display_df = display_df.rename(columns={"outcome_label": "outcome", "timing": "late"})
    display_df["rank_pct"] = display_df["rank_pct"].apply(lambda x: f"{float(x):.1%}" if pd.notna(x) else "—")
    display_df["predicted_return"] = display_df["predicted_return"].apply(
        lambda x: f"{float(x):+.2%}" if pd.notna(x) else "—"
    )
    display_df["realized_pnl"] = display_df["realized_pnl"].apply(
        lambda x: f"₹{float(x):+,.2f}" if pd.notna(x) else "—"
    )
    display_df["realized_ret"] = display_df["realized_ret"].apply(
        lambda x: f"{float(x):+.2%}" if pd.notna(x) else "—"
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.subheader("Inspect Decision Features (`features_json`)")
    for _, row in filtered.iterrows():
        pred_str = f"{float(row['predicted_return']):+.2%}" if pd.notna(row["predicted_return"]) else "N/A"
        rank_str = f"{float(row['rank_pct']):.1%}" if pd.notna(row["rank_pct"]) else "N/A"
        pnl_str = f" | P&L: ₹{float(row['realized_pnl']):+,.2f}" if pd.notna(row.get("realized_pnl")) else ""
        ret_str = f" ({float(row['realized_ret']):+.2%})" if pd.notna(row.get("realized_ret")) else ""
        late_tag = " · LATE" if row["timing"] == "LATE" else ""
        label = (
            f"{row['date']} [{row['mode']}{late_tag}] · {row['action']} · {row['symbol']} · "
            f"Pred: {pred_str} · Rank: {rank_str} · Outcome: {row['outcome_label']}{pnl_str}{ret_str}"
        )
        with st.expander(label, expanded=False):
            st.markdown(
                f"**Model:** `{row['model_version']}` &nbsp;|&nbsp; "
                f"**Created (IST):** `{row.get('created_at', 'N/A')}` &nbsp;|&nbsp; "
                f"**Timing:** `{row['timing']}`\n\n"
                f"**Reasoning:** {row['reasoning']}"
            )
            if row.get("reflection"):
                st.markdown(f"**Reflection:** `{row['reflection']}`")
            raw_json = row.get("features_json") or "{}"
            try:
                parsed = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
                st.json(parsed)
            except Exception:
                st.code(str(raw_json), language="json")

render_footer()

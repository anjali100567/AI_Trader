import json
from pathlib import Path
import sys
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dashboard.data import get_champion, get_daily_log, get_model_health, get_model_runs
from dashboard.ui import apply_dark_styles, dark_plotly_layout, render_footer

st.set_page_config(page_title="Model Health — AI Trader", page_icon="🩺", layout="wide")
apply_dark_styles()

st.title("Model Health & Training Runs")

champ = get_champion()
runs_df = get_model_runs()
health_df = get_model_health()
log_df = get_daily_log()

# Champion summary
st.subheader("Active Champion")
if champ:
    c1, c2, c3 = st.columns(3)
    c1.metric("Champion Version", champ.get("version", "Unknown"))
    c2.metric("Train End Date", champ.get("train_end_date", "N/A"))
    c3.metric("Promoted At", str(champ.get("promoted_at", "N/A"))[:19])
else:
    st.warning("No champion found in `models/champion.json`.")

# Live Model Health (model_health)
st.subheader("Live Model Health (`model_health`)")
if health_df.empty:
    st.info("No live `model_health` rows yet. Evening evaluation (`agent.evaluate`) populates daily live IC, rolling 20-day IC, and hit rate.")
else:
    col1, col2 = st.columns(2)

    fig_ic = go.Figure()
    fig_ic.add_trace(
        go.Bar(
            x=health_df["date"],
            y=health_df["live_ic"],
            name="Daily Live IC",
            marker_color=["#22c55e" if v >= 0 else "#ef4444" for v in health_df["live_ic"]],
            opacity=0.65,
        )
    )
    fig_ic.add_trace(
        go.Scatter(
            x=health_df["date"],
            y=health_df["rolling_ic_20d"],
            name="Rolling 20d IC",
            mode="lines+markers",
            line=dict(color="#60a5fa", width=2.5),
        )
    )
    fig_ic.add_hline(y=0.0, line_dash="dash", line_color="#6b7280")
    dark_plotly_layout(fig_ic, title="Live IC & 20-Day Rolling IC", xaxis_title="Date", yaxis_title="Spearman IC")
    col1.plotly_chart(fig_ic, use_container_width=True)

    fig_hr = go.Figure()
    fig_hr.add_trace(
        go.Scatter(
            x=health_df["date"],
            y=health_df["hit_rate"].astype(float) * 100.0,
            name="Hit Rate (%)",
            mode="lines+markers",
            line=dict(color="#a78bfa", width=2.5),
        )
    )
    fig_hr.add_hline(y=50.0, line_dash="dash", line_color="#6b7280")
    dark_plotly_layout(fig_hr, title="Daily Directional Hit Rate (%)", xaxis_title="Date", yaxis_title="Hit Rate (%)")
    col2.plotly_chart(fig_hr, use_container_width=True)

    st.dataframe(health_df.sort_values("date", ascending=False), use_container_width=True, hide_index=True)

# Model Runs History
st.subheader("Training & Retraining History (`model_runs`)")
if runs_df.empty:
    st.info("No `model_runs` recorded yet.")
else:
    champ_ver = champ.get("version") if champ else None
    parsed_rows = []
    for _, r in runs_df.iterrows():
        m = {}
        try:
            m = json.loads(r["metrics_json"]) if r.get("metrics_json") else {}
        except Exception:
            m = {}
        train_end = m.get("train_end_date")
        if not train_end and m.get("splits"):
            train_end = m["splits"][-1].get("train_end")
        ic = m.get("overall_ic", m.get("challenger_ic"))
        parsed_rows.append(
            {
                "version": r["version"],
                "is_champion": "✅" if r["version"] == champ_ver else "",
                "promoted": bool(r["promoted"]),
                "train_end_date": train_end or "N/A",
                "train_rows": r["train_rows"],
                "ic": round(float(ic), 4) if isinstance(ic, (int, float)) else None,
                "trained_on": str(r["trained_on"])[:19],
                "note": m.get("reason", m.get("note", "")),
            }
        )
    st.dataframe(pd.DataFrame(parsed_rows), use_container_width=True, hide_index=True)

# Daily Log
st.subheader("Daily Log (`daily_log`)")
if log_df.empty:
    st.info("No `daily_log` summaries recorded yet.")
else:
    st.dataframe(log_df[["date", "mode", "summary", "created_at"]], use_container_width=True, hide_index=True)

render_footer()

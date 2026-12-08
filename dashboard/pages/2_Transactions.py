from pathlib import Path
import sys
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dashboard.data import get_transactions
from dashboard.ui import apply_dark_styles, dark_plotly_layout, render_footer

st.set_page_config(page_title="Transactions — AI Trader", page_icon="💹", layout="wide")
apply_dark_styles()

st.title("Transactions")

tx_df = get_transactions()

if tx_df.empty:
    st.info("No executed transactions recorded yet.")
    render_footer()
    st.stop()

tx_df = tx_df.copy()

# Filters
f1, f2, f3 = st.columns(3)
all_dates = sorted(tx_df["date"].astype(str).unique(), reverse=True)
selected_dates = f1.multiselect("Filter by Date", options=all_dates, default=[])

all_symbols = sorted(tx_df["symbol"].astype(str).unique())
selected_symbols = f2.multiselect("Filter by Symbol", options=all_symbols, default=[])

outcome_filter = f3.selectbox("Outcome", options=["All", "WIN", "LOSS"])

filtered = tx_df.copy()
if selected_dates:
    filtered = filtered[filtered["date"].astype(str).isin(selected_dates)]
if selected_symbols:
    filtered = filtered[filtered["symbol"].astype(str).isin(selected_symbols)]
if outcome_filter in ("WIN", "LOSS"):
    filtered = filtered[filtered["outcome"] == outcome_filter]

# Summary metrics
total_pnl = float(filtered["pnl"].sum()) if not filtered.empty else 0.0
total_fees = float(filtered["fees"].sum()) if not filtered.empty else 0.0
if not filtered.empty and "outcome" in filtered.columns and filtered["outcome"].isin(["WIN", "LOSS"]).any():
    valid_o = filtered[filtered["outcome"].isin(["WIN", "LOSS"])]["outcome"]
    win_rate = float((valid_o == "WIN").mean())
else:
    win_rate = float((filtered["pnl"] > 0).mean()) if not filtered.empty else 0.0

m1, m2, m3, m4 = st.columns(4)
m1.metric("Trades", f"{len(filtered)}")
m2.metric("Net P&L", f"₹{total_pnl:+,.2f}")
m3.metric("Total Fees", f"₹{total_fees:,.2f}")
m4.metric("Win Rate", f"{win_rate:.1%}" if not filtered.empty else "N/A")

if filtered.empty:
    st.warning("No transactions match the selected filters.")
else:
    cols = ["date", "mode", "symbol", "side", "outcome", "qty", "entry_price", "exit_price", "fees", "pnl", "pnl_pct"]
    show_cols = [c for c in cols if c in filtered.columns]

    st.download_button(
        label="Download Filtered Transactions CSV",
        data=filtered[show_cols].to_csv(index=False).encode("utf-8"),
        file_name="ai_trader_transactions.csv",
        mime="text/csv",
    )

    st.dataframe(
        filtered[show_cols].style.format(
            {
                "qty": "{:.2f}",
                "entry_price": "₹{:,.2f}",
                "exit_price": "₹{:,.2f}",
                "fees": "₹{:,.2f}",
                "pnl": "₹{:+,.2f}",
                "pnl_pct": "{:+.2%}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    # Charts
    col_left, col_right = st.columns(2)

    chron = filtered.sort_values(by=["date", "id"], ascending=True).reset_index(drop=True)
    chron["cum_pnl"] = chron["pnl"].astype(float).cumsum()
    chron["trade_label"] = chron["date"].astype(str) + " · " + chron["symbol"].astype(str)

    fig_cum = go.Figure()
    fig_cum.add_trace(
        go.Scatter(
            x=list(range(1, len(chron) + 1)),
            y=chron["cum_pnl"],
            text=chron["trade_label"],
            hovertemplate="%{text}<br>Cumulative P&L: ₹%{y:,.2f}<extra></extra>",
            mode="lines+markers",
            fill="tozeroy",
            line=dict(color="#22c55e", width=2.5),
            fillcolor="rgba(34, 197, 94, 0.12)",
            name="Cumulative P&L",
        )
    )
    dark_plotly_layout(
        fig_cum,
        title="Cumulative Realized P&L",
        xaxis_title="Trade # (Chronological)",
        yaxis_title="Cumulative P&L (₹)",
    )
    col_left.plotly_chart(fig_cum, use_container_width=True)

    by_stock = (
        filtered.groupby("symbol", as_index=False)["pnl"]
        .sum()
        .sort_values("pnl", ascending=False)
    )
    colors = ["#22c55e" if v >= 0 else "#ef4444" for v in by_stock["pnl"]]
    fig_stock = go.Figure(
        go.Bar(
            x=by_stock["symbol"],
            y=by_stock["pnl"],
            marker_color=colors,
            hovertemplate="%{x}<br>Net P&L: ₹%{y:+,.2f}<extra></extra>",
            name="P&L by Stock",
        )
    )
    dark_plotly_layout(
        fig_stock,
        title="Net P&L by Stock",
        xaxis_title="Symbol",
        yaxis_title="Net P&L (₹)",
    )
    col_right.plotly_chart(fig_stock, use_container_width=True)

render_footer()

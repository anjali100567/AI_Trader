from pathlib import Path
import sys
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config


def apply_dark_styles() -> None:
    """Applies clean dark dashboard styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0b0f17;
            color: #e5e7eb;
        }
        [data-testid="stMetric"] {
            background-color: #131926;
            border: 1px solid #1f2937;
            border-radius: 10px;
            padding: 14px 16px;
        }
        [data-testid="stMetricLabel"] {
            color: #9ca3af;
            font-size: 0.85rem;
        }
        [data-testid="stMetricValue"] {
            color: #f9fafb;
            font-size: 1.55rem;
            white-space: normal;
            overflow: visible;
            text-overflow: unset;
        }
        [data-testid="stMetricValue"] > div {
            white-space: normal;
            overflow: visible;
            text-overflow: unset;
            overflow-wrap: anywhere;
        }
        .badge-replay {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 600;
            background-color: rgba(245, 158, 11, 0.16);
            color: #fbbf24;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }
        .badge-live {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 600;
            background-color: rgba(34, 197, 94, 0.16);
            color: #4ade80;
            border: 1px solid rgba(34, 197, 94, 0.35);
        }
        .dashboard-footer {
            margin-top: 2.5rem;
            padding-top: 0.9rem;
            border-top: 1px solid #1f2937;
            color: #9ca3af;
            font-size: 0.82rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Renders the standard disclaimer & cost assumptions footer on every page."""
    rt_pct = config.ROUND_TRIP_COST * 100.0
    st.markdown(
        f"""
        <div class="dashboard-footer">
            <strong>Assumptions &amp; Notice:</strong>
            Round-trip transaction cost applied: <strong>{rt_pct:.2f}%</strong>
            (brokerage/fees {config.FEE_PCT * 100:.3f}% + slippage {config.SLIPPAGE_PCT * 100:.3f}% per side).
            All dates strictly before <code>{config.LIVE_START_DATE}</code> are
            <strong>replay</strong> simulations, not live forward trades. Read-only view (5-minute cache TTL).
        </div>
        """,
        unsafe_allow_html=True,
    )


def dark_plotly_layout(fig, title: str = "", yaxis_title: str = "", xaxis_title: str = ""):
    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#111827",
        font=dict(color="#e5e7eb"),
        xaxis=dict(title=xaxis_title, gridcolor="#1f2937"),
        yaxis=dict(title=yaxis_title, gridcolor="#1f2937"),
        hovermode="x unified",
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig

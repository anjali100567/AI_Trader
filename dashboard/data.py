from typing import Optional
import pandas as pd

import config
import db


def label_replay_dates(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """
    Labels any row with date < config.LIVE_START_DATE as 'replay', else 'live'.
    """
    if df is None or df.empty:
        out = pd.DataFrame() if df is None else df.copy()
        out["mode"] = pd.Series(dtype="object")
        return out

    out = df.copy()
    out["mode"] = out[date_col].astype(str).apply(config.get_mode_label)
    return out


def load_portfolio_daily(db_path: Optional[str] = None) -> pd.DataFrame:
    """Loads portfolio_daily table with replay/live mode labels."""
    conn = db.get_conn(db_path)
    try:
        df = pd.read_sql_query("SELECT * FROM portfolio_daily ORDER BY date ASC", conn)
    finally:
        conn.close()
    return label_replay_dates(df)


def load_decisions(db_path: Optional[str] = None) -> pd.DataFrame:
    """Loads decisions table with replay/live mode labels."""
    conn = db.get_conn(db_path)
    try:
        df = pd.read_sql_query("SELECT * FROM decisions ORDER BY date DESC, id DESC", conn)
    finally:
        conn.close()
    return label_replay_dates(df)


def load_transactions(db_path: Optional[str] = None) -> pd.DataFrame:
    """Loads transactions table with replay/live mode labels."""
    conn = db.get_conn(db_path)
    try:
        df = pd.read_sql_query("SELECT * FROM transactions ORDER BY date DESC, id DESC", conn)
    finally:
        conn.close()
    return label_replay_dates(df)


def load_daily_log(db_path: Optional[str] = None) -> pd.DataFrame:
    """Loads daily_log table with replay/live mode labels."""
    conn = db.get_conn(db_path)
    try:
        df = pd.read_sql_query("SELECT * FROM daily_log ORDER BY date DESC", conn)
    finally:
        conn.close()
    return label_replay_dates(df)

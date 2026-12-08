import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config

CHAMPION_PATH = ROOT_DIR / "models" / "champion.json"
ARTIFACTS_DIR = ROOT_DIR / "models" / "artifacts"


def get_read_only_conn(db_path: Optional[str] = None) -> Optional[sqlite3.Connection]:
    """
    Opens the SQLite database strictly in read-only mode using URI `mode=ro`.
    Returns None if the database file does not exist.
    """
    path = Path(db_path) if db_path else Path(config.DB_PATH)
    if not path.exists():
        return None
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    cur = conn.cursor()
    cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    )
    return cur.fetchone() is not None


def _safe_query(
    table_name: str,
    query: str,
    params: Tuple[Any, ...] = (),
    expected_cols: Optional[List[str]] = None,
    db_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Executes a read-only SQL query and returns an empty DataFrame (never crashes)
    if the database or table is missing or empty.
    """
    cols = expected_cols or []
    conn = get_read_only_conn(db_path)
    if conn is None:
        return pd.DataFrame(columns=cols)
    try:
        if not _table_exists(conn, table_name):
            return pd.DataFrame(columns=cols)
        df = pd.read_sql_query(query, conn, params=params)
        if df.empty and cols:
            for c in cols:
                if c not in df.columns:
                    df[c] = pd.Series(dtype="object")
        return df
    except sqlite3.Error:
        return pd.DataFrame(columns=cols)
    finally:
        conn.close()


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
    df = _safe_query(
        "portfolio_daily",
        "SELECT * FROM portfolio_daily ORDER BY date ASC",
        expected_cols=["date", "cash", "holdings_value", "total_value", "nifty_value"],
        db_path=db_path,
    )
    return label_replay_dates(df)


def load_decisions(db_path: Optional[str] = None) -> pd.DataFrame:
    expected = [
        "id", "date", "symbol", "action", "tokens", "predicted_return",
        "rank_pct", "reasoning", "model_version", "features_json",
        "reflection", "outcome", "realized_pnl", "realized_ret", "late", "created_at",
    ]
    df = _safe_query(
        "decisions",
        "SELECT * FROM decisions ORDER BY date DESC, id DESC",
        expected_cols=expected,
        db_path=db_path,
    )
    for col in ("outcome", "realized_pnl", "realized_ret"):
        if col not in df.columns:
            df[col] = pd.Series(dtype="object")
    if "late" not in df.columns:
        df["late"] = 0
    return label_replay_dates(df)


def load_transactions(db_path: Optional[str] = None) -> pd.DataFrame:
    expected = [
        "id", "decision_id", "date", "symbol", "side", "qty",
        "entry_price", "exit_price", "fees", "pnl", "pnl_pct", "outcome",
    ]
    conn = get_read_only_conn(db_path)
    if conn is None:
        return label_replay_dates(pd.DataFrame(columns=expected))
    try:
        if not _table_exists(conn, "transactions"):
            return label_replay_dates(pd.DataFrame(columns=expected))
        has_dec_outcome = False
        if _table_exists(conn, "decisions"):
            d_cols = [r[1] for r in conn.execute("PRAGMA table_info(decisions)").fetchall()]
            has_dec_outcome = "outcome" in d_cols

        if has_dec_outcome:
            query = """
                SELECT t.*,
                       COALESCE(d.outcome, CASE WHEN t.pnl > 0 THEN 'WIN' ELSE 'LOSS' END) AS outcome
                FROM transactions t
                LEFT JOIN decisions d ON t.decision_id = d.id
                ORDER BY t.date DESC, t.id DESC
            """
        else:
            query = """
                SELECT t.*,
                       CASE WHEN t.pnl > 0 THEN 'WIN' ELSE 'LOSS' END AS outcome
                FROM transactions t
                ORDER BY t.date DESC, t.id DESC
            """
        df = pd.read_sql_query(query, conn)
        if df.empty:
            for c in expected:
                if c not in df.columns:
                    df[c] = pd.Series(dtype="object")
        return label_replay_dates(df)
    except sqlite3.Error:
        return label_replay_dates(pd.DataFrame(columns=expected))
    finally:
        conn.close()


def load_model_runs(db_path: Optional[str] = None) -> pd.DataFrame:
    return _safe_query(
        "model_runs",
        "SELECT * FROM model_runs ORDER BY trained_on DESC",
        expected_cols=["version", "trained_on", "train_rows", "metrics_json", "promoted"],
        db_path=db_path,
    )


def load_model_health(db_path: Optional[str] = None) -> pd.DataFrame:
    df = _safe_query(
        "model_health",
        "SELECT * FROM model_health ORDER BY date ASC",
        expected_cols=["date", "model_version", "live_ic", "rolling_ic_20d", "hit_rate", "n_preds"],
        db_path=db_path,
    )
    return label_replay_dates(df)


def load_daily_log(db_path: Optional[str] = None) -> pd.DataFrame:
    df = _safe_query(
        "daily_log",
        "SELECT * FROM daily_log ORDER BY date DESC",
        expected_cols=["date", "summary", "created_at"],
        db_path=db_path,
    )
    return label_replay_dates(df)


def load_champion(champion_path: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(champion_path) if champion_path else CHAMPION_PATH
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def format_outcome(outcome: Any) -> str:
    if outcome in ("WIN", "LOSS"):
        return str(outcome)
    return "—"


def compute_overview_metrics(
    pf_df: pd.DataFrame,
    tx_df: pd.DataFrame,
    dec_df: pd.DataFrame,
    starting_cash: float = config.STARTING_CASH,
) -> Dict[str, Any]:
    """Computes summary KPIs from portfolio_daily, transactions, and decisions."""
    if pf_df.empty:
        total_pnl = 0.0
        total_ret = 0.0
        max_dd = 0.0
        sharpe = 0.0
    else:
        latest_val = float(pf_df["total_value"].iloc[-1])
        total_pnl = latest_val - starting_cash
        total_ret = (latest_val / starting_cash) - 1.0

        vals = pf_df["total_value"].astype(float)
        rolling_max = vals.cummax()
        dd = (vals - rolling_max) / rolling_max
        max_dd = float(dd.min())

        daily_rets = vals.pct_change().dropna()
        if len(daily_rets) > 1 and daily_rets.std() > 1e-8:
            sharpe = float((daily_rets.mean() / daily_rets.std()) * np.sqrt(252))
        else:
            sharpe = 0.0

    trades_count = len(tx_df)
    win_rate = None
    if not dec_df.empty and "outcome" in dec_df.columns:
        valid_outcomes = dec_df[dec_df["outcome"].isin(["WIN", "LOSS"])]["outcome"]
        if len(valid_outcomes) > 0:
            win_rate = float((valid_outcomes == "WIN").mean())
    if win_rate is None and trades_count > 0 and "pnl" in tx_df.columns:
        win_rate = float((tx_df["pnl"].astype(float) > 0).mean())

    if not dec_df.empty and "action" in dec_df.columns:
        buy_dates = set(dec_df[dec_df["action"] == "BUY"]["date"].astype(str))
        no_trade_dates = set(dec_df[dec_df["action"] == "NO_TRADE"]["date"].astype(str))
        days_in_cash = len(no_trade_dates - buy_dates)
    elif not pf_df.empty:
        tx_dates = set(tx_df["date"].astype(str)) if not tx_df.empty else set()
        days_in_cash = int((~pf_df["date"].astype(str).isin(tx_dates)).sum())
    else:
        days_in_cash = 0

    return {
        "total_pnl": total_pnl,
        "total_return": total_ret,
        "win_rate": win_rate,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
        "trades_count": trades_count,
        "days_in_cash": days_in_cash,
    }


def load_day_price_context(target_date: str, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Loads read-only price bar & benchmark context for a specific date and its previous trading day."""
    conn = get_read_only_conn(db_path)
    if conn is None or not _table_exists(conn, "prices"):
        if conn:
            conn.close()
        return {"prev_date": None, "symbols_prev": 0, "symbols_today": 0, "nifty_prev": None, "vix_prev": None}

    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT MAX(date) FROM prices WHERE symbol = ? AND date < ?",
            (config.BENCHMARK, target_date),
        )
        r = cur.fetchone()
        prev_date = r[0] if r and r[0] else None

        symbols_today = cur.execute(
            "SELECT COUNT(DISTINCT symbol) FROM prices WHERE date = ?",
            (target_date,),
        ).fetchone()[0]

        symbols_prev = 0
        nifty_prev = None
        vix_prev = None
        if prev_date:
            symbols_prev = cur.execute(
                "SELECT COUNT(DISTINCT symbol) FROM prices WHERE date = ?",
                (prev_date,),
            ).fetchone()[0]
            nr = cur.execute(
                "SELECT close FROM prices WHERE symbol = ? AND date = ?",
                (config.BENCHMARK, prev_date),
            ).fetchone()
            nifty_prev = float(nr[0]) if nr else None
            vr = cur.execute(
                "SELECT close FROM prices WHERE symbol = '^INDIAVIX' AND date = ?",
                (prev_date,),
            ).fetchone()
            vix_prev = float(vr[0]) if vr else None

        return {
            "prev_date": prev_date,
            "symbols_prev": int(symbols_prev),
            "symbols_today": int(symbols_today),
            "nifty_prev": nifty_prev,
            "vix_prev": vix_prev,
        }
    except sqlite3.Error:
        return {"prev_date": None, "symbols_prev": 0, "symbols_today": 0, "nifty_prev": None, "vix_prev": None}
    finally:
        conn.close()


def score_top_stocks_for_date(
    prev_date: str,
    model_version: Optional[str],
    db_path: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Computes read-only cross-sectional features as of `prev_date` and scores all
    available symbols using `model_version` (if artifact exists).
    Returns (top_ranked_df, regime_info). Never modifies the DB.
    """
    if not prev_date or not model_version:
        return pd.DataFrame(), {}

    model_file = ARTIFACTS_DIR / f"{model_version}.joblib"
    if not model_file.exists():
        return pd.DataFrame(), {}

    conn = get_read_only_conn(db_path)
    if conn is None or not _table_exists(conn, "prices"):
        if conn:
            conn.close()
        return pd.DataFrame(), {}

    try:
        import joblib
        from features.builder import add_cross_sectional_features, build_features

        # Load price history up to prev_date in one read-only query
        prices_all = pd.read_sql_query(
            "SELECT date, symbol, open, high, low, close, volume FROM prices WHERE date <= ? ORDER BY date ASC",
            conn,
            params=(prev_date,),
        )
        if prices_all.empty:
            return pd.DataFrame(), {}

        nifty_df = prices_all[prices_all["symbol"] == config.BENCHMARK].copy()
        vix_df = prices_all[prices_all["symbol"] == "^INDIAVIX"].copy()

        all_feats = []
        for sym in config.NIFTY50_SYMBOLS:
            sym_df = prices_all[prices_all["symbol"] == sym]
            if sym_df.empty:
                continue
            f = build_features(
                sym,
                as_of_date=prev_date,
                price_df=sym_df,
                nifty_df=nifty_df,
                vix_df=vix_df,
            )
            if not f.empty:
                last_row = f[f["date"] == prev_date]
                if not last_row.empty:
                    all_feats.append(last_row)

        if not all_feats:
            return pd.DataFrame(), {}

        combined = pd.concat(all_feats, ignore_index=True)
        combined = add_cross_sectional_features(combined)

        model = joblib.load(model_file)
        if hasattr(model, "feature_names_in_"):
            feat_cols = list(model.feature_names_in_)
        else:
            from models.train import NON_FEATURE_COLS
            feat_cols = [c for c in combined.columns if c not in NON_FEATURE_COLS]

        combined["pred_excess"] = model.predict(combined[feat_cols])
        vol = combined["realized_vol_20"].fillna(0.20).clip(lower=0.05)
        combined["score"] = combined["pred_excess"] / vol
        combined["rank_pct"] = combined["score"].rank(pct=True)

        regime_info = {
            "as_of_date": prev_date,
            "vix_above_p80": bool(combined["vix_above_p80"].iloc[0] == 1.0) if "vix_above_p80" in combined.columns else False,
            "nifty_above_50d": bool(combined["nifty_above_ma_50"].iloc[0] == 1.0) if "nifty_above_ma_50" in combined.columns else True,
            "vix_level": float(combined["vix_level"].iloc[0]) if "vix_level" in combined.columns else 0.0,
            "vix_p80_1y": float(combined["vix_p80_1y"].iloc[0]) if "vix_p80_1y" in combined.columns else 0.0,
        }

        ranked = combined.sort_values(by="score", ascending=False).reset_index(drop=True)
        return ranked[["symbol", "pred_excess", "score", "rank_pct", "rsi_14", "realized_vol_20"]], regime_info
    except Exception:
        return pd.DataFrame(), {}
    finally:
        conn.close()


# ---- Streamlit 5-minute TTL cached wrappers ----

@st.cache_data(ttl=300)
def get_portfolio_daily() -> pd.DataFrame:
    return load_portfolio_daily()


@st.cache_data(ttl=300)
def get_decisions() -> pd.DataFrame:
    return load_decisions()


@st.cache_data(ttl=300)
def get_transactions() -> pd.DataFrame:
    return load_transactions()


@st.cache_data(ttl=300)
def get_model_runs() -> pd.DataFrame:
    return load_model_runs()


@st.cache_data(ttl=300)
def get_model_health() -> pd.DataFrame:
    return load_model_health()


@st.cache_data(ttl=300)
def get_daily_log() -> pd.DataFrame:
    return load_daily_log()


@st.cache_data(ttl=300)
def get_champion() -> Dict[str, Any]:
    return load_champion()


@st.cache_data(ttl=300)
def get_day_price_context(target_date: str) -> Dict[str, Any]:
    return load_day_price_context(target_date)


@st.cache_data(ttl=300)
def get_day_top_ranked(prev_date: str, model_version: Optional[str]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    return score_top_stocks_for_date(prev_date, model_version)

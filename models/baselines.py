from typing import Optional
import numpy as np
import pandas as pd

import config
import db
from models.train import FEATURES_PARQUET_PATH, OOS_PREDICTIONS_PATH

def generate_baseline_predictions(
    parquet_path: Optional[str] = None,
    oos_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Generates baseline prediction signals aligned with the exact (date, symbol)
    index of the model's out-of-sample test period.

    Baselines:
    1. Random: uniform random score for each stock each day.
    2. Momentum: 20-day return (`ret_20d`) as the ranking prediction signal.
    3. Nifty Buy-and-Hold: benchmark performance tracking.
    """
    oos_file = oos_path or str(OOS_PREDICTIONS_PATH)
    oos_df = pd.read_parquet(oos_file)

    feat_file = parquet_path or str(FEATURES_PARQUET_PATH)
    feat_df = pd.read_parquet(feat_file)

    # Merge ret_20d from features into the test dates/symbols
    aligned = oos_df[["date", "symbol", "actual"]].merge(
        feat_df[["date", "symbol", "ret_20d", "realized_vol_20"]],
        on=["date", "symbol"],
        how="left",
    )

    # 1. Random baseline: reproducible seed per date/symbol
    np.random.seed(42)
    aligned["pred_random"] = np.random.normal(0, 0.01, size=len(aligned))

    # 2. Momentum baseline: 20-day trailing return
    aligned["pred_momentum"] = aligned["ret_20d"].fillna(0.0)

    # 3. Model prediction from OOS
    aligned["pred_model"] = oos_df["pred"].values

    return aligned

def get_nifty_daily_returns(
    start_date: str,
    end_date: str,
    db_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetches daily returns for the Nifty benchmark (^NSEI) across the backtest dates.
    """
    conn = db.get_conn(db_path)
    try:
        query = """
            SELECT date, close FROM prices
            WHERE symbol = ? AND date >= ? AND date <= ?
            ORDER BY date ASC
        """
        nifty = pd.read_sql_query(query, conn, params=(config.BENCHMARK, start_date, end_date))
        if nifty.empty:
            return pd.DataFrame(columns=["date", "nifty_ret"])

        # Shifted return: close(D+1)/close(D) - 1 or daily pct change
        nifty["nifty_ret"] = nifty["close"].pct_change()
        return nifty.dropna(subset=["nifty_ret"]).reset_index(drop=True)
    finally:
        conn.close()

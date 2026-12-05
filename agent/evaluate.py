import argparse
from datetime import datetime
import json
import logging
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
import db
from agent.calendar import is_trading_day
from agent.decide import build_morning_features, get_model, get_previous_trading_day

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("agent.evaluate")

def run_review(
    date: Optional[str] = None,
    db_path: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Daily post-market evaluation and health monitoring:
    1. Checks calendar.
    2. Uses predictions from morning (or scores all Nifty 50 stocks as of previous close D_prev).
    3. Computes realized next-day excess return vs Nifty on date D:
       R_stock = close(D) / close(D_prev) - 1
       R_nifty = nifty_close(D) / nifty_close(D_prev) - 1
       Excess = R_stock - R_nifty
    4. Computes daily live IC (Spearman correlation between predicted excess and realized excess).
    5. Computes 20-day rolling IC from model_health history.
    6. Computes hit rate: fraction of stocks where sign(pred) == sign(realized).
    7. Stores metrics into model_health table.
    8. Writes a plain-text daily summary to daily_log table.
    """
    today_str = date or datetime.now().strftime("%Y-%m-%d")

    if not is_trading_day(today_str):
        logger.info(f"Review skipped: {today_str} is not an active trading day.")
        return {}

    db.init_db(db_path)

    # 1. Previous trading day
    prev_date = get_previous_trading_day(today_str, db_path=db_path)
    if not prev_date:
        logger.warning(f"No previous trading day found before {today_str}.")
        return {}

    # 2. Load model
    model, model_version, _ = get_model(model_name, db_path=db_path)

    # 3. Build features as of prev_date (same features available in morning)
    feat_df, regime_info = build_morning_features(prev_date, db_path=db_path)
    if feat_df.empty:
        logger.warning(f"No features available as of {prev_date} for review.")
        return {}

    if hasattr(model, "feature_names_in_"):
        feature_cols = list(model.feature_names_in_)
    else:
        from models.train import NON_FEATURE_COLS
        feature_cols = [c for c in feat_df.columns if c not in NON_FEATURE_COLS]

    # Model predictions across ALL universe stocks
    preds = model.predict(feat_df[feature_cols])
    feat_df["pred_excess"] = preds

    # 4. Fetch realized prices on prev_date and today_str for all stocks + benchmark
    conn = db.get_conn(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT date, symbol, close FROM prices
            WHERE date IN (?, ?)
            """,
            (prev_date, today_str),
        )
        price_rows = cur.fetchall()
    finally:
        conn.close()

    price_df = pd.DataFrame([dict(r) for r in price_rows])
    if price_df.empty:
        logger.warning(f"No price records found on {prev_date} or {today_str}.")
        return {}

    pivot_prices = price_df.pivot(index="symbol", columns="date", values="close")
    if prev_date not in pivot_prices.columns or today_str not in pivot_prices.columns:
        logger.warning(f"Incomplete price data for comparison between {prev_date} and {today_str}.")
        return {}

    # Realized returns
    pivot_prices["stock_ret"] = (pivot_prices[today_str] / pivot_prices[prev_date]) - 1.0

    if config.BENCHMARK not in pivot_prices.index:
        nifty_ret = 0.0
    else:
        nifty_ret = float(pivot_prices.loc[config.BENCHMARK, "stock_ret"])

    pivot_prices["realized_excess"] = pivot_prices["stock_ret"] - nifty_ret

    # Merge predictions with realized returns
    eval_df = feat_df[["symbol", "pred_excess"]].merge(
        pivot_prices[["realized_excess"]].reset_index(),
        on="symbol",
        how="inner",
    ).dropna()

    if len(eval_df) < 5:
        logger.warning(f"Insufficient stock predictions ({len(eval_df)}) to evaluate live IC.")
        return {}

    # 5. Metrics calculation
    live_ic, _ = spearmanr(eval_df["pred_excess"], eval_df["realized_excess"])
    if np.isnan(live_ic):
        live_ic = 0.0
    live_ic = float(live_ic)

    hit_rate = float(np.mean(np.sign(eval_df["pred_excess"]) == np.sign(eval_df["realized_excess"])))
    n_preds = len(eval_df)

    # 6. Fetch past live ICs to calculate rolling 20-day IC
    conn = db.get_conn(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT live_ic FROM model_health
            WHERE model_version = ? AND date < ?
            ORDER BY date DESC LIMIT 19
            """,
            (model_version, today_str),
        )
        past_ics = [row["live_ic"] for row in cur.fetchall() if row["live_ic"] is not None]
    finally:
        conn.close()

    all_ics_20 = [live_ic] + past_ics
    rolling_ic_20d = float(np.mean(all_ics_20)) if all_ics_20 else live_ic

    # 7. Insert or replace into model_health
    health_record = {
        "date": today_str,
        "model_version": model_version,
        "live_ic": live_ic,
        "rolling_ic_20d": rolling_ic_20d,
        "hit_rate": hit_rate,
        "n_preds": n_preds,
    }

    conn = db.get_conn(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO model_health (date, model_version, live_ic, rolling_ic_20d, hit_rate, n_preds)
                VALUES (:date, :model_version, :live_ic, :rolling_ic_20d, :hit_rate, :n_preds)
                """,
                health_record,
            )
    finally:
        conn.close()

    # 8. Fetch today's portfolio performance and decisions for summary log
    pf_state = db.fetch_one("SELECT total_value, cash FROM portfolio_daily WHERE date = ?", (today_str,), db_path=db_path)
    today_decisions = db.fetch_all("SELECT symbol, action, rank_pct FROM decisions WHERE date = ?", (today_str,), db_path=db_path)
    actions_taken = [f"{d['action']}:{d['symbol']}" for d in today_decisions] if today_decisions else ["NONE"]

    nav_val = pf_state["total_value"] if pf_state else config.STARTING_CASH
    mode = config.get_mode_label(today_str)

    summary_text = (
        f"Date: {today_str} [{mode}] | Model: {model_version} | Live IC: {live_ic:+.4f} | "
        f"Rolling 20d IC: {rolling_ic_20d:+.4f} | Hit Rate: {hit_rate:.1%} | "
        f"Nifty Ret: {nifty_ret:+.2%} | Portfolio NAV: ₹{nav_val:,.2f} | "
        f"Decisions: [{', '.join(actions_taken)}]"
    )

    now_iso = datetime.now().isoformat()
    conn = db.get_conn(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO daily_log (date, summary, created_at)
                VALUES (?, ?, ?)
                """,
                (today_str, summary_text, now_iso),
            )
    finally:
        conn.close()

    logger.info(f"Daily Review Complete: {summary_text}")
    return health_record

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live Daily Evaluation and Health Monitor")
    parser.add_argument("--date", type=str, default=None, help="Evaluation date in YYYY-MM-DD")
    parser.add_argument("--model", type=str, default=None, help="Model version")
    args = parser.parse_args()

    res = run_review(date=args.date, model_name=args.model)
    if res:
        mode = config.get_mode_label(res["date"])
        print(f"\n--- Model Health Evaluation ({res['date']} [{mode}]) ---")
        print(f"Model: {res['model_version']}")
        print(f"Daily Live IC: {res['live_ic']:+.4f}")
        print(f"Rolling 20-Day IC: {res['rolling_ic_20d']:+.4f}")
        print(f"Directional Hit Rate: {res['hit_rate']:.2%}")
        print(f"Number of Stocks Evaluated: {res['n_preds']}")

import argparse
from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

import config
import db
from agent.backtest import run_simulation
from models.train import ARTIFACTS_DIR, compute_daily_ic, load_dataset, train_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("models.retrain")

CHAMPION_PATH = Path(config.BASE_DIR) / "models" / "champion.json"


def get_last_friday(target_date: Optional[str] = None) -> str:
    """
    Returns the YYYY-MM-DD date of the most recent Friday strictly on or before target_date.
    """
    dt = datetime.strptime(target_date, "%Y-%m-%d") if target_date else datetime.now()
    days_behind = (dt.weekday() - 4) % 7
    friday_dt = dt - timedelta(days=days_behind)
    return friday_dt.strftime("%Y-%m-%d")


def load_or_init_champion(db_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Loads current champion metadata from models/champion.json.
    If none exists, identifies the latest promoted model from model_runs or defaults to xgb_v2.
    """
    if CHAMPION_PATH.exists():
        try:
            with open(CHAMPION_PATH, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Could not read champion.json: {e}")

    conn = db.get_conn(db_path)
    try:
        cur = conn.cursor()
        cur.execute("SELECT version, metrics_json FROM model_runs WHERE promoted = 1 ORDER BY trained_on DESC LIMIT 1")
        row = cur.fetchone()
        if not row:
            cur.execute("SELECT version, metrics_json FROM model_runs WHERE version LIKE 'xgb_v2%' ORDER BY trained_on DESC LIMIT 1")
            row = cur.fetchone()

        if row:
            version = row["version"]
            mdata = json.loads(row["metrics_json"]) if row["metrics_json"] else {}
            train_end = mdata.get("train_end_date")
            if not train_end and mdata.get("splits"):
                train_end = mdata["splits"][-1].get("train_end")
            champ = {
                "version": version,
                "train_end_date": train_end,
                "promoted_at": datetime.now().isoformat(),
            }
            with open(CHAMPION_PATH, "w") as f:
                json.dump(champ, f, indent=2)
            return champ
    finally:
        conn.close()

    return {"version": "xgb_v2_20261122_142911", "train_end_date": "2026-09-04"}


def split_retrain_windows(
    train_pool: pd.DataFrame,
    eval_days: int = 60,
    champ_train_end: Optional[str] = None,
    target_gap_days: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits train_pool (already filtered to date <= cutoff_friday) into:
    - train_sub: training data for the temporary challenger, ending strictly before
      the comparison window with a target_gap_days trading-day gap so neither
      features nor 1-day targets overlap the comparison window.
    - eval_sub: the last `eval_days` trading days, further restricted to dates
      strictly > `champ_train_end` so the comparison is out-of-sample for BOTH models.
    """
    unique_dates = sorted(train_pool["date"].unique())
    if len(unique_dates) <= eval_days + target_gap_days:
        raise ValueError("Not enough dates to form out-of-sample evaluation window.")

    eval_window_dates = unique_dates[-eval_days:]
    eval_start_date = eval_window_dates[0]

    # Leave `target_gap_days` trading days between temporary challenger's last
    # training row and eval_start_date so 1-day forward targets never touch eval_sub.
    temp_train_end = unique_dates[-(eval_days + target_gap_days + 1)]
    train_sub = train_pool[train_pool["date"] <= temp_train_end].copy()

    eval_mask = train_pool["date"].isin(set(eval_window_dates))
    if champ_train_end:
        eval_mask = eval_mask & (train_pool["date"] > champ_train_end)
    eval_sub = train_pool[eval_mask].copy()

    if not train_sub.empty and not eval_sub.empty:
        assert train_sub["date"].max() < eval_start_date
        assert train_sub["date"].max() < eval_sub["date"].min()
        if champ_train_end:
            assert eval_sub["date"].min() > champ_train_end

    return train_sub, eval_sub


def evaluate_on_period(
    model: Any,
    test_df: pd.DataFrame,
    feature_cols: list,
    prices_df: pd.DataFrame,
    target_col: str = "target_excess_ret_1d",
) -> Tuple[float, Dict[str, Any]]:
    """
    Computes average daily IC and simulates net backtest at 0.15% round-trip cost
    over test_df.
    """
    preds = model.predict(test_df[feature_cols])
    pred_df = pd.DataFrame(
        {
            "date": test_df["date"].values,
            "symbol": test_df["symbol"].values,
            "pred": preds,
            "actual": test_df[target_col].values,
        }
    )
    if "realized_vol_20" in test_df.columns:
        pred_df["realized_vol_20"] = test_df["realized_vol_20"].values

    avg_ic = compute_daily_ic(pred_df)

    fee_015 = 0.0015 / 4.0
    slip_015 = 0.0015 / 4.0
    _, _, metrics = run_simulation(
        pred_df,
        prices_df=prices_df,
        pred_col="pred",
        fee_pct=fee_015,
        slippage_pct=slip_015,
        cost_aware_threshold=True,
        regime_filter=True,
    )
    return avg_ic, metrics


def run_weekly_retrain(
    as_of_date: Optional[str] = None,
    ic_margin: float = 0.005,
    db_path: Optional[str] = None,
    parquet_path: Optional[str] = None,
    artifacts_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Weekly challenger retraining pipeline (out-of-sample for BOTH models):
    1. Determines cutoff = last Friday strictly on or before as_of_date.
    2. Loads features dataset up to cutoff (date <= cutoff).
    3. Splits into temporary challenger train window (ending 60 trading days + 1-day gap
       before cutoff) and comparison window (last 60 trading days, strictly > champion train_end_date).
    4. Trains temporary challenger on train_sub and compares against champion on eval_sub.
    5. Promotes ONLY IF temp challenger beats champion by `ic_margin` AND max drawdown
       is not worse.
    6. ONLY IF promoted: trains the final challenger on ALL data up to cutoff (train_pool),
       saves its artifact, sets promoted=1 in model_runs, and updates models/champion.json.
    """
    db.init_db(db_path)
    out_artifacts_dir = Path(artifacts_dir) if artifacts_dir else ARTIFACTS_DIR
    current_date = as_of_date or datetime.now().strftime("%Y-%m-%d")
    cutoff_friday = get_last_friday(current_date)
    logger.info(f"Weekly retrain initiated for {current_date} (Cutoff Friday: {cutoff_friday})")

    df, feature_cols = load_dataset(parquet_path=parquet_path, target_col="target_excess_ret_1d")

    train_pool = df[df["date"] <= cutoff_friday].copy()
    if len(train_pool) < 250:
        logger.error("Insufficient historical data up to cutoff.")
        return {"promoted": False, "reason": "Insufficient data"}

    champ_meta = load_or_init_champion(db_path=db_path)
    champ_version = champ_meta["version"]
    champ_train_end = champ_meta.get("train_end_date")

    try:
        train_sub, eval_sub = split_retrain_windows(
            train_pool,
            eval_days=60,
            champ_train_end=champ_train_end,
            target_gap_days=1,
        )
    except ValueError as e:
        logger.error(str(e))
        return {"promoted": False, "champion_version": champ_version, "reason": str(e)}

    if eval_sub.empty:
        reason = (
            f"Challenger not promoted: no out-of-sample days available after champion "
            f"train_end_date ({champ_train_end}) up to {cutoff_friday}."
        )
        logger.info(reason)
        return {"promoted": False, "champion_version": champ_version, "challenger_version": None, "reason": reason}

    logger.info(
        f"Training temporary challenger on {len(train_sub)} rows (up to {train_sub['date'].max()}) "
        f"and evaluating OOS on {eval_sub['date'].nunique()} days ({eval_sub['date'].min()} -> {eval_sub['date'].max()}, {len(eval_sub)} rows)..."
    )

    temp_challenger_model = train_model(train_sub, feature_cols, target_col="target_excess_ret_1d")
    challenger_version = f"xgb_challenger_{cutoff_friday.replace('-', '')}_{datetime.now().strftime('%H%M%S')}"

    champ_path = out_artifacts_dir / f"{champ_version}.joblib"
    if not champ_path.exists():
        champ_path = ARTIFACTS_DIR / f"{champ_version}.joblib"
    if not champ_path.exists():
        champ_path = ARTIFACTS_DIR / f"{champ_version}"
    champion_model = joblib.load(champ_path)

    conn = db.get_conn(db_path)
    try:
        prices_df = pd.read_sql_query(
            "SELECT date, symbol, open, close FROM prices WHERE date <= ? ORDER BY date ASC",
            conn,
            params=(cutoff_friday,),
        )
    finally:
        conn.close()

    champ_ic, champ_metrics = evaluate_on_period(
        champion_model, eval_sub, feature_cols, prices_df
    )
    chall_ic, chall_metrics = evaluate_on_period(
        temp_challenger_model, eval_sub, feature_cols, prices_df
    )

    champ_dd = champ_metrics.get("max_drawdown", 0.0)
    chall_dd = chall_metrics.get("max_drawdown", 0.0)

    logger.info(f"Champion ({champ_version}): OOS IC={champ_ic:.4f}, Net Ret={champ_metrics['net_return']:.2%}, Max DD={champ_dd:.2%}")
    logger.info(f"Temp Challenger: OOS IC={chall_ic:.4f}, Net Ret={chall_metrics['net_return']:.2%}, Max DD={chall_dd:.2%}")

    ic_condition = (chall_ic >= champ_ic + ic_margin)
    dd_condition = (chall_dd >= champ_dd - 0.005)

    promoted = False
    if ic_condition and dd_condition:
        promoted = True
        reason = (
            f"Challenger outperformed champion: IC ({chall_ic:.4f} vs {champ_ic:.4f}, {chall_ic - champ_ic:+.4f} >= +{ic_margin:.4f}) "
            f"and DD not worse ({chall_dd:.2%} vs {champ_dd:.2%})."
        )
        logger.info(f"PROMOTION GRANTED: {reason}")
    else:
        reasons = []
        if not ic_condition:
            reasons.append(f"IC gain insufficient ({chall_ic - champ_ic:+.4f} < margin +{ic_margin:.4f})")
        if not dd_condition:
            reasons.append(f"Max DD was worse ({chall_dd:.2%} vs {champ_dd:.2%})")
        reason = f"Challenger not promoted: {'; '.join(reasons)}."
        logger.info(f"CHAMPION RETAINED: {reason}")

    final_train_end = train_sub["date"].max()
    final_train_rows = len(train_sub)

    if promoted:
        # Only if the temporary challenger wins: train the FINAL challenger on ALL data up to cutoff
        final_train_end = train_pool["date"].max()
        final_train_rows = len(train_pool)
        logger.info(
            f"Training final challenger {challenger_version} on all {final_train_rows} rows "
            f"up to cutoff ({final_train_end})..."
        )
        final_challenger_model = train_model(train_pool, feature_cols, target_col="target_excess_ret_1d")
        out_artifacts_dir.mkdir(parents=True, exist_ok=True)
        chall_model_path = out_artifacts_dir / f"{challenger_version}.joblib"
        joblib.dump(final_challenger_model, chall_model_path)

    metrics_record = {
        "train_end_date": final_train_end,
        "temp_train_end_date": train_sub["date"].max(),
        "eval_start": eval_sub["date"].min(),
        "eval_end": eval_sub["date"].max(),
        "eval_days": int(eval_sub["date"].nunique()),
        "challenger_ic": chall_ic,
        "champion_ic": champ_ic,
        "challenger_net_return": chall_metrics["net_return"],
        "champion_net_return": champ_metrics["net_return"],
        "challenger_max_dd": chall_dd,
        "champion_max_dd": champ_dd,
        "reason": reason,
    }

    if promoted:
        conn = db.get_conn(db_path)
        try:
            with conn:
                conn.execute("UPDATE model_runs SET promoted = 0")
        finally:
            conn.close()

    db.insert_row(
        "model_runs",
        {
            "version": challenger_version,
            "trained_on": datetime.now().isoformat(),
            "train_rows": final_train_rows,
            "metrics_json": json.dumps(metrics_record),
            "promoted": 1 if promoted else 0,
        },
        db_path=db_path,
    )

    if promoted:
        champion_data = {
            "version": challenger_version,
            "train_end_date": final_train_end,
            "promoted_at": datetime.now().isoformat(),
            "metrics": metrics_record,
        }
        with open(CHAMPION_PATH, "w") as f:
            json.dump(champion_data, f, indent=2)

    return {
        "promoted": promoted,
        "challenger_version": challenger_version,
        "champion_version": champ_version,
        "reason": reason,
        "metrics": metrics_record,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Weekly Model Retraining & Evaluation Loop")
    parser.add_argument("--date", type=str, default=None, help="Retrain reference date in YYYY-MM-DD")
    parser.add_argument("--margin", type=float, default=0.005, help="IC margin for promotion")
    args = parser.parse_args()

    res = run_weekly_retrain(as_of_date=args.date, ic_margin=args.margin)
    print("\n--- Weekly Retraining Summary ---")
    print(f"Promoted: {res['promoted']}")
    print(f"Challenger: {res['challenger_version']}")
    print(f"Champion: {res['champion_version']}")
    print(f"Outcome: {res['reason']}")

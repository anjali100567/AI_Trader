import argparse
from datetime import datetime, timedelta
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

import config
import db
from agent.calendar import is_late_decision, is_trading_day, now_ist, today_ist
from features.builder import add_cross_sectional_features, build_features, load_symbol_prices
from ingest.fetcher import update_latest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("agent.decide")

ARTIFACTS_DIR = Path(config.BASE_DIR) / "models" / "artifacts"
CHAMPION_PATH = Path(config.BASE_DIR) / "models" / "champion.json"


def _lookup_train_end_date(version: str, db_path: Optional[str] = None) -> Optional[str]:
    """Looks up train_end_date from model_runs.metrics_json (top-level or last split)."""
    try:
        run_row = db.fetch_one(
            "SELECT metrics_json FROM model_runs WHERE version = ?",
            (version,),
            db_path=db_path,
        )
        if run_row and run_row["metrics_json"]:
            mdata = json.loads(run_row["metrics_json"])
            if mdata.get("train_end_date"):
                return mdata["train_end_date"]
            splits = mdata.get("splits") or []
            if splits and isinstance(splits[-1], dict):
                return splits[-1].get("train_end")
    except Exception as e:
        logger.debug(f"Could not fetch train_end_date for {version} from DB: {e}")
    return None


def get_model(
    model_name_or_path: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Tuple[Any, str, Optional[str]]:
    """
    Loads a model artifact and its train_end_date.
    - If model_name_or_path is given (replay mode), loads that artifact and fetches
      train_end_date from model_runs.
    - Otherwise (live mode), strictly requires a valid models/champion.json with no
      silent fallback to any other artifact.
    Returns (model, version, train_end_date).
    """
    if model_name_or_path:
        p = Path(model_name_or_path)
        if not p.exists():
            p = ARTIFACTS_DIR / f"{model_name_or_path}.joblib"
            if not p.exists():
                p = ARTIFACTS_DIR / model_name_or_path
        if not p.exists():
            raise FileNotFoundError(f"Model artifact '{model_name_or_path}' not found in {ARTIFACTS_DIR}.")
        version = p.stem
        model = joblib.load(p)
        train_end_date = _lookup_train_end_date(version, db_path=db_path)
        logger.info(f"Loaded replay/explicit model: {version} (train_end_date: {train_end_date})")
        return model, version, train_end_date

    champ_path = CHAMPION_PATH
    if not champ_path.exists():
        raise FileNotFoundError(
            f"Champion model config not found at {champ_path}. "
            "Cannot run decide without a champion model (pass --model for replay mode)."
        )

    try:
        cdata = json.loads(champ_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in champion config {champ_path}: {e}") from e

    if not isinstance(cdata, dict) or not cdata.get("version") or not isinstance(cdata["version"], str):
        raise ValueError(
            f"Invalid champion config at {champ_path}: expected a JSON object with a non-empty 'version' string."
        )

    version = cdata["version"]
    p = ARTIFACTS_DIR / f"{version}.joblib"
    if not p.exists():
        p_alt = ARTIFACTS_DIR / version
        if p_alt.exists():
            p = p_alt
        else:
            raise FileNotFoundError(
                f"Champion model artifact '{version}' referenced by {champ_path} not found at {p}."
            )

    model = joblib.load(p)
    train_end_date = cdata.get("train_end_date") or _lookup_train_end_date(version, db_path=db_path)
    if not train_end_date:
        raise ValueError(
            f"Invalid champion config at {champ_path}: missing 'train_end_date' for champion '{version}'."
        )

    logger.info(f"Loaded champion model: {version} (train_end_date: {train_end_date})")
    return model, version, train_end_date

def get_previous_trading_day(target_date: str, db_path: Optional[str] = None) -> Optional[str]:
    """
    Finds the latest available trading date in DB strictly before target_date.
    """
    conn = db.get_conn(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT MAX(date) AS prev_date FROM prices WHERE symbol = ? AND date < ?",
            (config.BENCHMARK, target_date),
        )
        row = cur.fetchone()
        return row["prev_date"] if row and row["prev_date"] else None
    finally:
        conn.close()

def build_morning_features(
    as_of_date: str,
    db_path: Optional[str] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Builds feature matrix for all Nifty 50 stocks using data strictly up to as_of_date (previous close).
    Returns (feature_df, regime_info).
    """
    symbols = config.NIFTY50_SYMBOLS
    nifty_df = load_symbol_prices(config.BENCHMARK, db_path=db_path)
    vix_df = load_symbol_prices("^INDIAVIX", db_path=db_path)

    nifty_df = nifty_df[nifty_df["date"] <= as_of_date].copy()
    vix_df = vix_df[vix_df["date"] <= as_of_date].copy()

    all_feats = []
    for sym in symbols:
        try:
            f = build_features(
                sym,
                as_of_date=as_of_date,
                db_path=db_path,
                nifty_df=nifty_df,
                vix_df=vix_df,
            )
            if not f.empty:
                last_row = f[f["date"] == as_of_date]
                if not last_row.empty:
                    all_feats.append(last_row)
        except Exception as e:
            logger.debug(f"Error computing features for {sym}: {e}")

    if not all_feats:
        return pd.DataFrame(), {}

    combined = pd.concat(all_feats, ignore_index=True)
    combined = add_cross_sectional_features(combined)

    vix_above_p80 = bool(combined["vix_above_p80"].iloc[0] == 1.0) if "vix_above_p80" in combined.columns else False
    nifty_above_50d = bool(combined["nifty_above_ma_50"].iloc[0] == 1.0) if "nifty_above_ma_50" in combined.columns else True

    regime_info = {
        "as_of_date": as_of_date,
        "vix_above_p80": vix_above_p80,
        "nifty_above_50d": nifty_above_50d,
        "vix_level": float(combined["vix_level"].iloc[0]) if "vix_level" in combined.columns else 0.0,
    }

    return combined, regime_info

def run_morning(
    date: Optional[str] = None,
    model_name: Optional[str] = None,
    db_path: Optional[str] = None,
    update_data: bool = True,
) -> List[Dict[str, Any]]:
    """
    Morning decision engine:
    1. Checks calendar (weekends/holidays).
    2. Idempotency check: if decisions already exist for this date, returns existing.
    3. Runs incremental update_latest() if requested.
    4. Finds previous trading day D_prev, builds features strictly up to D_prev close.
    5. Validates model cutoff: asserts decision_date > model train_end_date (fails loudly if violated).
    6. Scores stocks, applies regime filter & cost-aware threshold.
    7. Records BUY picks or NO_TRADE decision into the 'decisions' table.
    """
    today_str = date or today_ist()

    # 1. Calendar check
    if not is_trading_day(today_str):
        logger.info(f"Morning decide skipped: {today_str} is not an active trading day.")
        return []

    # 2. Idempotency check
    db.init_db(db_path)
    existing_decisions = db.fetch_all(
        "SELECT * FROM decisions WHERE date = ?",
        (today_str,),
        db_path=db_path
    )
    if existing_decisions:
        logger.info(f"Decisions already exist for {today_str} ({len(existing_decisions)} rows). Skipping.")
        return [dict(r) for r in existing_decisions]

    # 3. Load model and verify cutoff constraint
    model, model_version, train_end_date = get_model(model_name, db_path=db_path)
    if train_end_date:
        if today_str <= train_end_date:
            err_msg = (
                f"LOOKAHEAD VIOLATION: Decision date {today_str} is not strictly after "
                f"model {model_version} train_end_date ({train_end_date})!"
            )
            logger.error(err_msg)
            raise ValueError(err_msg)

    # 4. Update recent data if requested
    if update_data:
        logger.info("Running ingest update_latest()...")
        try:
            update_latest(db_path=db_path)
        except Exception as e:
            logger.warning(f"Could not update latest market data: {e}")

    # 5. Find previous trading day
    prev_date = get_previous_trading_day(today_str, db_path=db_path)
    if not prev_date:
        logger.error(f"No previous trading day found in DB before {today_str}.")
        return []

    logger.info(f"Running morning decisions for {today_str} using data up to {prev_date} close.")
    feat_df, regime_info = build_morning_features(prev_date, db_path=db_path)

    if feat_df.empty:
        logger.error(f"No feature data available as of {prev_date}.")
        return []

    # 6. Feature selection and prediction
    if hasattr(model, "feature_names_in_"):
        feature_cols = list(model.feature_names_in_)
    else:
        from models.train import NON_FEATURE_COLS
        feature_cols = [c for c in feat_df.columns if c not in NON_FEATURE_COLS]

    preds = model.predict(feat_df[feature_cols])
    feat_df["pred_excess"] = preds

    vol = feat_df["realized_vol_20"].fillna(0.20).clip(lower=0.05)
    feat_df["score"] = feat_df["pred_excess"] / vol
    feat_df["rank_pct"] = feat_df["score"].rank(pct=True)

    round_trip_cost = config.ROUND_TRIP_COST
    cost_aware_threshold = 2.0 * round_trip_cost

    vix_bad = regime_info.get("vix_above_p80", False)
    nifty_bad = not regime_info.get("nifty_above_50d", True)

    decisions_to_insert = []
    now_dt = now_ist()
    now_iso = now_dt.isoformat()
    is_late = 1 if (today_str >= config.LIVE_START_DATE and is_late_decision(today_str, now_dt)) else 0
    if is_late:
        logger.warning(f"Decision for {today_str} is running LATE at {now_iso} (after 09:15 IST).")

    # Check regime filter
    if vix_bad or nifty_bad:
        reason = (
            f"Regime filter triggered on {prev_date}: "
            f"VIX above 80th pct ({regime_info.get('vix_level', 0.0):.1f})={vix_bad}, "
            f"Nifty below 50d MA={nifty_bad}."
        )
        logger.info(f"NO_TRADE: {reason}")
        dec_row = {
            "date": today_str,
            "symbol": "CASH",
            "action": "NO_TRADE",
            "tokens": 0.0,
            "predicted_return": 0.0,
            "rank_pct": 0.0,
            "reasoning": reason,
            "model_version": model_version,
            "features_json": json.dumps(regime_info),
            "reflection": "",
            "late": is_late,
            "created_at": now_iso,
        }
        dec_id = db.insert_row("decisions", dec_row, db_path=db_path)
        dec_row["id"] = dec_id
        return [dec_row]

    # Check cost-aware threshold
    qualifying = feat_df[feat_df["pred_excess"] > cost_aware_threshold].copy()
    if qualifying.empty:
        max_pred = float(feat_df["pred_excess"].max()) if not feat_df.empty else 0.0
        reason = (
            f"No stocks passed cost-aware threshold of {cost_aware_threshold:.2%} "
            f"(2x round-trip cost). Highest predicted excess was {max_pred:.2%}."
        )
        logger.info(f"NO_TRADE: {reason}")
        dec_row = {
            "date": today_str,
            "symbol": "CASH",
            "action": "NO_TRADE",
            "tokens": 0.0,
            "predicted_return": max_pred,
            "rank_pct": 0.0,
            "reasoning": reason,
            "model_version": model_version,
            "features_json": json.dumps({"max_pred": max_pred, "threshold": cost_aware_threshold}),
            "reflection": "",
            "late": is_late,
            "created_at": now_iso,
        }
        dec_id = db.insert_row("decisions", dec_row, db_path=db_path)
        dec_row["id"] = dec_id
        return [dec_row]

    qualifying = qualifying.sort_values(by="score", ascending=False)
    selected = qualifying.head(config.MAX_POSITIONS)

    num_picks = len(selected)
    weight_per_pick = min(1.0 / num_picks, config.MAX_POSITION_PCT)

    for _, row in selected.iterrows():
        sym = row["symbol"]
        pred_val = float(row["pred_excess"])
        rank_pct_val = float(row["rank_pct"])

        rsi_val = float(row.get("rsi_14", 50.0))
        rsi_rk = float(row.get("rank_rsi_14", 0.5)) * 100.0
        vol_rk = float(row.get("rank_volatility_20d", 0.5)) * 100.0
        nifty_above = bool(row.get("nifty_above_ma_50", 1.0) == 1.0)

        reasoning = (
            f"pred excess +{pred_val:.2%}, score {float(row['score']):.2f}, "
            f"RSI {rsi_val:.1f} (rank {rsi_rk:.0f}%), vol rank {vol_rk:.0f}%, "
            f"VIX below p80 threshold, Nifty above 50d MA={nifty_above}"
        )

        feat_dict = {
            "pred_excess": pred_val,
            "score": float(row["score"]),
            "realized_vol_20": float(row.get("realized_vol_20", 0.2)),
            "rsi_14": rsi_val,
            "rank_rsi_14": float(row.get("rank_rsi_14", 0.5)),
            "rank_volume_ratio": float(row.get("rank_volume_ratio", 0.5)),
            "ret_5d": float(row.get("ret_5d", 0.0)),
        }

        dec_row = {
            "date": today_str,
            "symbol": sym,
            "action": "BUY",
            "tokens": weight_per_pick,
            "predicted_return": pred_val,
            "rank_pct": rank_pct_val,
            "reasoning": reasoning,
            "model_version": model_version,
            "features_json": json.dumps(feat_dict),
            "reflection": "",
            "late": is_late,
            "created_at": now_iso,
        }
        dec_id = db.insert_row("decisions", dec_row, db_path=db_path)
        dec_row["id"] = dec_id
        decisions_to_insert.append(dec_row)
        logger.info(f"BUY decision logged for {sym}: weight={weight_per_pick:.1%}, {reasoning}")

    return decisions_to_insert

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live Morning Decision Engine")
    parser.add_argument("--date", type=str, default=None, help="Trading date in YYYY-MM-DD")
    parser.add_argument("--model", type=str, default=None, help="Model artifact name or version")
    parser.add_argument("--no-update", action="store_true", help="Skip yfinance update_latest call")
    args = parser.parse_args()

    results = run_morning(date=args.date, model_name=args.model, update_data=not args.no_update)
    target_d = args.date or today_ist()
    mode = config.get_mode_label(target_d)
    print(f"\n--- Morning Decisions ({target_d} [{mode}]) ---")
    if not results:
        print("No decisions generated (market closed or already processed).")
    for d in results:
        print(f"[{d['action']}] {d['symbol']}: weight={d['tokens']:.1%}, rank_pct={d['rank_pct']:.2f}")
        print(f"  Reason: {d['reasoning']}")

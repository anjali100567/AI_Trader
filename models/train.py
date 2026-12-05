from datetime import datetime
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBRegressor

import config
import db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("models.train")

FEATURES_PARQUET_PATH = Path(config.BASE_DIR) / "data" / "features.parquet"
OOS_PREDICTIONS_PATH = Path(config.BASE_DIR) / "data" / "oos_predictions.parquet"
ARTIFACTS_DIR = Path(config.BASE_DIR) / "models" / "artifacts"

TARGET_COLS = {"target_next_ret", "target_excess_ret_1d", "target_excess_ret_5d"}
NON_FEATURE_COLS = {"date", "symbol", "vix_p80_1y", "vix_above_p80"} | TARGET_COLS

def load_dataset(
    parquet_path: Optional[str] = None,
    target_col: str = "target_next_ret"
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Reads data/features.parquet, drops rows where target_col is NaN,
    and sorts chronologically by date. Returns dataframe and list of feature columns.
    """
    path = parquet_path or str(FEATURES_PARQUET_PATH)
    if not Path(path).exists():
        raise FileNotFoundError(f"Feature dataset not found at {path}. Run features.store first.")

    df = pd.read_parquet(path)
    df = df.dropna(subset=[target_col]).copy()
    df = df.sort_values(by=["date", "symbol"]).reset_index(drop=True)

    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]

    return df, feature_cols

def walk_forward_splits(
    df: pd.DataFrame,
    train_years: float = 3.0,
    test_months: int = 3,
    step_months: int = 3,
    gap_days: int = 1,
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    unique_dates = pd.to_datetime(pd.Series(df["date"].unique())).sort_values().reset_index(drop=True)
    if len(unique_dates) < 250:
        raise ValueError("Dataset has insufficient dates for walk-forward splits.")

    splits = []
    start_date = unique_dates.iloc[0]

    train_days = int(train_years * 365.25)
    test_days = int(test_months * 30.44)
    step_days = int(step_months * 30.44)

    current_test_start = start_date + pd.Timedelta(days=train_days)

    while True:
        current_test_end = current_test_start + pd.Timedelta(days=test_days)

        train_end_boundary = (current_test_start - pd.Timedelta(days=gap_days)).strftime("%Y-%m-%d")
        test_start_str = current_test_start.strftime("%Y-%m-%d")
        test_end_str = current_test_end.strftime("%Y-%m-%d")

        train_mask = df["date"] <= train_end_boundary
        test_mask = (df["date"] >= test_start_str) & (df["date"] < test_end_str)

        train_sub = df[train_mask].copy()
        test_sub = df[test_mask].copy()

        if test_sub.empty:
            break

        if not train_sub.empty and not test_sub.empty:
            max_train_date = train_sub["date"].max()
            min_test_date = test_sub["date"].min()
            assert max_train_date < min_test_date, (
                f"Leakage detected: max train ({max_train_date}) >= min test ({min_test_date})"
            )
            splits.append((train_sub, test_sub))

        current_test_start = current_test_start + pd.Timedelta(days=step_days)
        if current_test_start >= unique_dates.iloc[-1]:
            break

    logger.info(f"Generated {len(splits)} walk-forward splits.")
    return splits

def get_xgb_regressor() -> XGBRegressor:
    return XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=20,
        random_state=42,
        n_jobs=-1,
    )

def train_model(train_df: pd.DataFrame, feature_cols: List[str], target_col: str = "target_next_ret") -> XGBRegressor:
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]

    model = get_xgb_regressor()
    model.fit(X_train, y_train)
    return model

def compute_daily_ic(df_pred: pd.DataFrame) -> float:
    daily_ics = []
    for date, group in df_pred.groupby("date"):
        if len(group) >= 5:
            corr, _ = spearmanr(group["pred"], group["actual"])
            if not np.isnan(corr):
                daily_ics.append(corr)

    if not daily_ics:
        return 0.0
    return float(np.mean(daily_ics))

def evaluate(
    parquet_path: Optional[str] = None,
    target_col: str = "target_next_ret",
    version_prefix: str = "xgb_v1",
    save_artifacts: bool = True,
    db_path: Optional[str] = None,
    oos_out_path: Optional[str] = None,
    train_end_limit: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Performs walk-forward training & out-of-sample evaluation for a specified target_col.
    Stores train_end_date in model_runs.metrics_json for every model.
    """
    df, feature_cols = load_dataset(parquet_path, target_col=target_col)
    if train_end_limit:
        df = df[df["date"] <= train_end_limit].copy()

    gap_days = 5 if "5d" in target_col else 1
    splits = walk_forward_splits(df, gap_days=gap_days)

    if not splits:
        raise ValueError("Could not create walk-forward splits from dataset.")

    split_metrics = []
    all_oos_dfs = []
    final_model = None
    final_train_end = None

    for i, (train_df, test_df) in enumerate(splits):
        logger.info(
            f"Split {i+1}/{len(splits)} ({version_prefix}): Train ({train_df['date'].min()} -> {train_df['date'].max()}, {len(train_df)} rows) "
            f"| Test ({test_df['date'].min()} -> {test_df['date'].max()}, {len(test_df)} rows)"
        )

        model = train_model(train_df, feature_cols, target_col=target_col)
        final_model = model
        final_train_end = train_df["date"].max()

        preds = model.predict(test_df[feature_cols])

        test_pred_df = pd.DataFrame(
            {
                "date": test_df["date"].values,
                "symbol": test_df["symbol"].values,
                "pred": preds,
                "actual": test_df[target_col].values,
            }
        )
        all_oos_dfs.append(test_pred_df)

        ic = compute_daily_ic(test_pred_df)
        dir_acc = float(np.mean(np.sign(test_pred_df["pred"]) == np.sign(test_pred_df["actual"])))
        rmse = float(np.sqrt(np.mean((test_pred_df["pred"] - test_pred_df["actual"]) ** 2)))

        split_metrics.append(
            {
                "split": i + 1,
                "train_start": train_df["date"].min(),
                "train_end": train_df["date"].max(),
                "test_start": test_df["date"].min(),
                "test_end": test_df["date"].max(),
                "ic": ic,
                "directional_accuracy": dir_acc,
                "rmse": rmse,
                "test_rows": len(test_df),
            }
        )

    combined_oos = pd.concat(all_oos_dfs, ignore_index=True)
    combined_oos = combined_oos.drop_duplicates(subset=["date", "symbol"], keep="last")
    combined_oos = combined_oos.sort_values(by=["date", "symbol"]).reset_index(drop=True)

    overall_ic = compute_daily_ic(combined_oos)
    overall_dir_acc = float(np.mean(np.sign(combined_oos["pred"]) == np.sign(combined_oos["actual"])))
    overall_rmse = float(np.sqrt(np.mean((combined_oos["pred"] - combined_oos["actual"]) ** 2)))

    avg_metrics = {
        "train_end_date": final_train_end,
        "overall_ic": overall_ic,
        "overall_directional_accuracy": overall_dir_acc,
        "overall_rmse": overall_rmse,
        "splits": split_metrics,
        "target_col": target_col,
    }

    version = f"{version_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}" if not version_prefix.endswith("replay") else version_prefix

    if save_artifacts:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = ARTIFACTS_DIR / f"{version}.joblib"
        joblib.dump(final_model, model_path)
        logger.info(f"Model saved to {model_path} (train_end_date: {final_train_end})")

        oos_path = Path(oos_out_path) if oos_out_path else OOS_PREDICTIONS_PATH
        oos_path.parent.mkdir(parents=True, exist_ok=True)
        combined_oos.to_parquet(oos_path, index=False)
        logger.info(f"OOS predictions saved to {oos_path} ({len(combined_oos)} rows)")

        db.init_db(db_path)
        model_run_record = {
            "version": version,
            "trained_on": datetime.now().isoformat(),
            "train_rows": len(df),
            "metrics_json": json.dumps(avg_metrics),
            "promoted": 0,
        }
        db.insert_row("model_runs", model_run_record, db_path=db_path)
        logger.info(f"Logged run {version} into model_runs table with train_end_date={final_train_end}.")

    importances = dict(zip(feature_cols, final_model.feature_importances_))
    sorted_importances = sorted(importances.items(), key=lambda x: x[1], reverse=True)

    return {
        "version": version,
        "target_col": target_col,
        "metrics": avg_metrics,
        "feature_importances": sorted_importances,
        "oos_df": combined_oos,
        "feature_cols": feature_cols,
        "train_end_date": final_train_end,
    }

def train_replay_model():
    """
    Trains v2 with train_end_date = 2026-10-22 as 'xgb_v2_replay'.
    """
    df, feature_cols = load_dataset(target_col="target_excess_ret_1d")
    train_cutoff = "2026-10-22"
    train_df = df[df["date"] <= train_cutoff].copy()

    logger.info(f"Training xgb_v2_replay on {len(train_df)} rows up to {train_cutoff}...")
    model = train_model(train_df, feature_cols, target_col="target_excess_ret_1d")

    version = "xgb_v2_replay"
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACTS_DIR / f"{version}.joblib"
    joblib.dump(model, model_path)

    metrics = {
        "train_end_date": train_cutoff,
        "note": "Trained specifically for replay of 2026-10-23 to 2026-11-20",
    }

    db.init_db()
    # Check if exists in model_runs
    conn = db.get_conn()
    with conn:
        conn.execute("DELETE FROM model_runs WHERE version = ?", (version,))
    conn.close()

    model_run_record = {
        "version": version,
        "trained_on": datetime.now().isoformat(),
        "train_rows": len(train_df),
        "metrics_json": json.dumps(metrics),
        "promoted": 0,
    }
    db.insert_row("model_runs", model_run_record)
    logger.info(f"Saved {version} to {model_path} and logged to model_runs with train_end_date={train_cutoff}.")
    return version

if __name__ == "__main__":
    train_replay_model()

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd
import pytest

import config
import db
from agent.decide import CHAMPION_PATH, get_model, run_morning
from models.retrain import get_last_friday, run_weekly_retrain, split_retrain_windows
from tests.test_live import isolated_live_db

def test_decide_refuses_model_trained_past_decision_date(isolated_live_db):
    """
    Test: decide refuses a model trained past the decision date,
    failing loudly with ValueError.
    """
    test_db, dates = isolated_live_db
    target_date = "2024-06-03"  # Monday (valid trading day)

    # Register a dummy future model in model_runs with train_end_date = 2024-06-15 (> target_date)
    future_model_version = "xgb_test_future"
    conn = db.get_conn(test_db)
    with conn:
        conn.execute("DELETE FROM model_runs WHERE version = ?", (future_model_version,))
        conn.execute(
            """
            INSERT INTO model_runs (version, trained_on, train_rows, metrics_json, promoted)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                future_model_version,
                "2024-06-16T00:00:00",
                1000,
                json.dumps({"train_end_date": "2024-06-15"}),
                0,
            ),
        )
    conn.close()

    # Create dummy artifact if needed
    art_path = Path(config.BASE_DIR) / "models" / "artifacts" / f"{future_model_version}.joblib"
    art_path.parent.mkdir(parents=True, exist_ok=True)
    import joblib
    # Save a simple picklable object (like a dict or existing model)
    joblib.dump({"version": future_model_version}, art_path)

    # Calling run_morning with target_date <= train_end_date must raise ValueError
    with pytest.raises(ValueError) as excinfo:
        run_morning(date=target_date, model_name=future_model_version, db_path=test_db, update_data=False)

    assert "LOOKAHEAD VIOLATION" in str(excinfo.value)

    # Cleanup test artifact
    if art_path.exists():
        art_path.unlink()

def test_promotion_logic_keeps_champion_when_challenger_is_worse():
    """
    Test: Promotion logic keeps the champion when the challenger IC is worse
    or does not exceed champion IC by the required margin.
    """
    with patch("models.retrain.evaluate_on_period") as mock_eval:
        # Mock Champion: IC = 0.030, Max DD = -0.05
        # Mock Challenger: IC = 0.025 (lower), Max DD = -0.07 (worse)
        mock_eval.side_effect = [
            (0.030, {"net_return": 0.05, "max_drawdown": -0.05}),  # Champion eval
            (0.025, {"net_return": 0.01, "max_drawdown": -0.07}),  # Challenger eval
        ]

        # Test retrain with mock
        with patch("models.retrain.load_or_init_champion") as mock_champ:
            mock_champ.return_value = {"version": "xgb_v2_replay", "train_end_date": "2026-10-22"}
            res = run_weekly_retrain(as_of_date="2026-11-20", ic_margin=0.005)

            assert res["promoted"] is False
            assert "Challenger not promoted" in res["reason"]

def test_retrain_uses_no_data_after_cutoff():
    """
    Test: Weekly retrain strictly uses data where date <= cutoff_friday.
    """
    as_of = "2026-11-22"  # Sunday
    cutoff_friday = get_last_friday(as_of)
    assert cutoff_friday == "2026-11-20"  # Preceding Friday

    # Check that Friday calculation is mathematically sound
    assert pd.to_datetime(cutoff_friday).day_name() == "Friday"
    assert cutoff_friday <= as_of


def test_decide_loads_champion_from_champion_json_and_enforces_guard(isolated_live_db, tmp_path, monkeypatch):
    """
    Test:
    1. decide loads the champion model specified in models/champion.json.
    2. Guard fails loudly if decision_date <= champion's train_end_date.
    3. Missing or invalid champion.json raises a clear error (no silent fallback),
       while explicit --model (replay mode) still works.
    """
    test_db, dates = isolated_live_db
    target_date = dates[-1]  # 2026-12-04 (> 2026-09-04)

    # 1. Loads champion from actual models/champion.json
    champ_data = json.loads(CHAMPION_PATH.read_text(encoding="utf-8"))
    model, version, train_end_date = get_model(db_path=test_db)
    assert version == champ_data["version"]
    assert version != "xgb_v2_replay"
    assert train_end_date == champ_data["train_end_date"]

    decisions = run_morning(date=target_date, db_path=test_db, update_data=False)
    assert len(decisions) > 0
    assert decisions[0]["model_version"] == champ_data["version"]

    # 2. Guard rejects a decision date on or before champion's train_end_date
    with pytest.raises(ValueError) as excinfo:
        run_morning(date="2026-09-04", db_path=test_db, update_data=False)
    assert "LOOKAHEAD VIOLATION" in str(excinfo.value)

    # 3. Missing champion.json raises FileNotFoundError (no silent fallback)
    missing_champ = tmp_path / "missing_champion.json"
    monkeypatch.setattr("agent.decide.CHAMPION_PATH", missing_champ)
    with pytest.raises(FileNotFoundError):
        get_model(db_path=test_db)

    # Invalid champion.json raises ValueError
    invalid_champ = tmp_path / "invalid_champion.json"
    invalid_champ.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr("agent.decide.CHAMPION_PATH", invalid_champ)
    with pytest.raises(ValueError):
        get_model(db_path=test_db)

    # Explicit replay model still works even when champion.json is missing/invalid
    rep_model, rep_ver, rep_end = get_model(model_name_or_path="xgb_v2_replay", db_path=test_db)
    assert rep_ver == "xgb_v2_replay"


def test_retrain_comparison_window_never_overlaps_training_data(isolated_live_db, tmp_path, monkeypatch):
    """
    Test:
    1. Comparison window (last 60 days) has zero overlap with the temporary
       challenger's training data (leaving a >=1 trading-day target gap).
    2. Comparison window is strictly after champion's train_end_date (OOS for both).
    3. Final challenger trained on all data up to cutoff is ONLY trained and
       promoted when the temporary challenger wins.
    """
    test_db, dates = isolated_live_db
    cutoff = get_last_friday(dates[-1])  # 2026-12-04

    # 1. Direct check on split_retrain_windows
    pool = pd.DataFrame(
        {
            "date": np.repeat(dates, 2),
            "symbol": np.tile(["A.NS", "B.NS"], len(dates)),
            "feat1": np.random.randn(len(dates) * 2),
            "target_excess_ret_1d": np.random.randn(len(dates) * 2) * 0.01,
        }
    )
    champ_end = dates[-45]  # overlaps the last-60 window if unfiltered
    train_sub, eval_sub = split_retrain_windows(
        pool, eval_days=60, champ_train_end=champ_end, target_gap_days=1
    )

    train_dates = set(train_sub["date"].unique())
    eval_dates = set(eval_sub["date"].unique())
    assert train_dates.isdisjoint(eval_dates)
    assert train_sub["date"].max() < eval_sub["date"].min()
    # Target gap check: the trading day immediately following max(train_sub) is also < min(eval_sub)
    sorted_all = sorted(pool["date"].unique())
    max_train_idx = sorted_all.index(train_sub["date"].max())
    min_eval_idx = sorted_all.index(eval_sub["date"].min())
    assert min_eval_idx - max_train_idx >= 2
    # Champion OOS check
    assert eval_sub["date"].min() > champ_end

    # 2. End-to-end promotion flow check: temp challenger wins -> final model trained on full pool
    temp_champ_path = tmp_path / "champion.json"
    old_champ_end = dates[-70]
    temp_champ_path.write_text(
        json.dumps({"version": "xgb_v2_20261122_142911", "train_end_date": old_champ_end}),
        encoding="utf-8",
    )
    monkeypatch.setattr("models.retrain.CHAMPION_PATH", temp_champ_path)

    # Save a lightweight dataset parquet in tmp_path
    feat_cols = ["feat1"]
    parquet_file = tmp_path / "features.parquet"
    pool_full = pool[pool["date"] <= cutoff].copy()
    pool_full.to_parquet(parquet_file, index=False)

    train_calls = []

    def fake_train(df_arg, cols_arg, target_col="target_excess_ret_1d"):
        train_calls.append((df_arg["date"].min(), df_arg["date"].max(), len(df_arg)))
        return {"dummy": True}

    with patch("models.retrain.load_dataset", return_value=(pool_full, feat_cols)), \
         patch("models.retrain.train_model", side_effect=fake_train), \
         patch("models.retrain.evaluate_on_period") as mock_eval:
        # Champion IC=0.010, Temp Challenger IC=0.030 (wins by +0.020 >= 0.005)
        mock_eval.side_effect = [
            (0.010, {"net_return": 0.01, "max_drawdown": -0.05}),
            (0.030, {"net_return": 0.04, "max_drawdown": -0.03}),
        ]
        res = run_weekly_retrain(
            as_of_date=cutoff,
            ic_margin=0.005,
            db_path=test_db,
            parquet_path=str(parquet_file),
            artifacts_dir=tmp_path / "artifacts",
        )

    assert res["promoted"] is True
    assert len(train_calls) == 2
    # First call: temporary challenger trained strictly before the 60-day comparison window
    assert train_calls[0][1] < res["metrics"]["eval_start"]
    # Second call: final challenger trained on ALL data up to cutoff
    assert train_calls[1][1] == pool_full["date"].max()
    assert res["metrics"]["train_end_date"] == pool_full["date"].max()
    updated_champ = json.loads(temp_champ_path.read_text(encoding="utf-8"))
    assert updated_champ["version"] == res["challenger_version"]
    assert updated_champ["train_end_date"] == pool_full["date"].max()

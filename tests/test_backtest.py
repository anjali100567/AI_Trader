import numpy as np
import pandas as pd
import pytest

from agent.backtest import run_simulation
from features.builder import add_cross_sectional_features
from models.train import walk_forward_splits

def test_cross_sectional_features_same_date_only():
    """
    Test: Cross-sectional features are calculated strictly per date.
    Data on date D2 cannot affect the rank of stocks on date D1.
    """
    df_d1 = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01", "2024-01-01"],
            "symbol": ["A.NS", "B.NS", "C.NS"],
            "ret_5d": [0.01, 0.05, 0.03],
            "ret_20d": [0.10, 0.20, 0.15],
            "rsi_14": [45.0, 65.0, 55.0],
            "vol_ratio": [1.1, 1.5, 0.8],
            "realized_vol_20": [0.15, 0.25, 0.20],
            "relative_strength_20d": [0.02, 0.08, 0.05],
        }
    )

    # Cross-sectional features on D1 alone
    d1_ranks = add_cross_sectional_features(df_d1)
    d1_ret_5d_rank = d1_ranks.set_index("symbol")["rank_ret_5d"].to_dict()

    # Now add D2 data with extreme values
    df_d2 = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-02", "2024-01-02"],
            "symbol": ["A.NS", "B.NS", "C.NS"],
            "ret_5d": [0.99, -0.99, 0.50],
            "ret_20d": [0.99, -0.99, 0.50],
            "rsi_14": [90.0, 10.0, 50.0],
            "vol_ratio": [10.0, 0.1, 2.0],
            "realized_vol_20": [0.80, 0.05, 0.30],
            "relative_strength_20d": [0.90, -0.50, 0.20],
        }
    )
    df_combined = pd.concat([df_d1, df_d2], ignore_index=True)
    combined_ranks = add_cross_sectional_features(df_combined)

    # Check that D1 ranks inside combined_ranks are 100% identical to d1_ranks
    d1_sub = combined_ranks[combined_ranks["date"] == "2024-01-01"].set_index("symbol")
    for sym in ["A.NS", "B.NS", "C.NS"]:
        assert np.isclose(d1_sub.loc[sym, "rank_ret_5d"], d1_ret_5d_rank[sym]), (
            f"Cross-sectional lookahead violation for {sym}!"
        )

def test_walk_forward_splits_no_leakage():
    """
    Split test: For every walk-forward split, max(train date) is strictly
    less than min(test date), with at least a 1-day gap.
    """
    dates = pd.date_range("2020-01-01", periods=1200, freq="B").strftime("%Y-%m-%d")
    df = pd.DataFrame(
        {
            "date": np.repeat(dates, 5),
            "symbol": np.tile(["S1", "S2", "S3", "S4", "S5"], len(dates)),
            "feat1": np.random.randn(len(dates) * 5),
            "target_next_ret": np.random.randn(len(dates) * 5) * 0.01,
        }
    )

    splits = walk_forward_splits(df, train_years=3.0, test_months=3, step_months=3, gap_days=1)
    assert len(splits) > 0

    for i, (train_df, test_df) in enumerate(splits):
        max_train = train_df["date"].max()
        min_test = test_df["date"].min()

        assert max_train < min_test, f"Split {i} leakage: max_train={max_train} >= min_test={min_test}"

        train_dt = pd.to_datetime(max_train)
        test_dt = pd.to_datetime(min_test)
        assert (test_dt - train_dt).days >= 1

def test_backtest_zero_predictions_stays_cash():
    """
    Backtest test: With predictions below the threshold (or zero),
    the portfolio stays 100% cash and value is unchanged.
    """
    dates = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
    predictions_df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "symbol": ["A.NS", "B.NS", "A.NS", "B.NS"],
            "pred": [0.001, 0.002, -0.005, 0.000],
            "realized_vol_20": [0.15, 0.15, 0.15, 0.15],
        }
    )

    prices_df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03", "2024-01-03"],
            "symbol": ["A.NS", "B.NS", "A.NS", "B.NS", "A.NS", "B.NS"],
            "open": [100.0, 200.0, 102.0, 202.0, 105.0, 205.0],
            "close": [101.0, 201.0, 104.0, 204.0, 106.0, 206.0],
        }
    )

    starting_cash = 100000.0
    equity_df, trades_df, metrics = run_simulation(
        predictions_df=predictions_df,
        prices_df=prices_df,
        min_threshold=0.003,
        starting_cash=starting_cash,
    )

    assert len(trades_df) == 0
    assert metrics["num_trades"] == 0
    assert metrics["total_return"] == 0.0
    assert (equity_df["cash"] == starting_cash).all()
    assert (equity_df["total_value"] == starting_cash).all()

def test_cost_test_higher_fees_lower_final_value():
    """
    Cost test: With fees raised, the final portfolio value is always lower.
    """
    predictions_df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02"],
            "symbol": ["A.NS", "A.NS"],
            "pred": [0.02, 0.02],
            "realized_vol_20": [0.15, 0.15],
        }
    )

    prices_df = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "symbol": ["A.NS", "A.NS", "A.NS"],
            "open": [100.0, 102.0, 104.0],
            "close": [101.0, 103.0, 105.0],
        }
    )

    eq_low_fee, _, _ = run_simulation(
        predictions_df=predictions_df,
        prices_df=prices_df,
        fee_pct=0.0005,
        slippage_pct=0.0002,
    )

    eq_high_fee, _, _ = run_simulation(
        predictions_df=predictions_df,
        prices_df=prices_df,
        fee_pct=0.01,
        slippage_pct=0.005,
    )

    assert len(eq_low_fee) > 0 and len(eq_high_fee) > 0
    final_val_low = eq_low_fee["total_value"].iloc[-1]
    final_val_high = eq_high_fee["total_value"].iloc[-1]

    assert final_val_low > final_val_high, (
        f"Expected lower value with higher costs: low={final_val_low}, high={final_val_high}"
    )

from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest

import config
import db
from features.builder import build_features
from features.store import build_all
from ingest.fetcher import clean_data, fetch_history, upsert_prices

@pytest.fixture
def sample_price_history():
    """
    Generates synthetic daily OHLCV price history for 300 days for
    a test stock, benchmark (^NSEI), and ^INDIAVIX.
    """
    dates = pd.date_range(start="2024-01-01", periods=300, freq="B").strftime("%Y-%m-%d")
    np.random.seed(42)

    # Stock prices
    stock_close = 1000.0 * np.cumprod(1 + np.random.normal(0.0005, 0.015, len(dates)))
    stock_df = pd.DataFrame(
        {
            "date": dates,
            "symbol": "RELIANCE.NS",
            "open": stock_close * (1 + np.random.uniform(-0.005, 0.005, len(dates))),
            "high": stock_close * (1 + np.random.uniform(0.001, 0.02, len(dates))),
            "low": stock_close * (1 - np.random.uniform(0.001, 0.02, len(dates))),
            "close": stock_close,
            "volume": np.random.randint(100000, 5000000, len(dates)).astype(float),
        }
    )

    # Benchmark prices
    nifty_close = 20000.0 * np.cumprod(1 + np.random.normal(0.0003, 0.01, len(dates)))
    nifty_df = pd.DataFrame(
        {
            "date": dates,
            "symbol": "^NSEI",
            "open": nifty_close * 0.999,
            "high": nifty_close * 1.008,
            "low": nifty_close * 0.992,
            "close": nifty_close,
            "volume": np.random.randint(5000000, 20000000, len(dates)).astype(float),
        }
    )

    # VIX prices
    vix_close = 14.0 + np.cumsum(np.random.normal(0, 0.3, len(dates)))
    vix_close = np.clip(vix_close, 10.0, 30.0)
    vix_df = pd.DataFrame(
        {
            "date": dates,
            "symbol": "^INDIAVIX",
            "open": vix_close,
            "high": vix_close * 1.05,
            "low": vix_close * 0.95,
            "close": vix_close,
            "volume": np.zeros(len(dates)),
        }
    )

    return stock_df, nifty_df, vix_df

def test_fetcher_with_mocked_dataframe(tmp_path):
    """
    Test fetcher data cleaning, upsert, and retry handling using mocked yfinance data.
    """
    test_db = str(tmp_path / "test_trader.db")
    db.init_db(test_db)

    # Create dummy raw yfinance DataFrame
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    raw_df = pd.DataFrame(
        {
            "Open": [100.0, 101.0, np.nan, 103.0, 104.0],
            "High": [105.0, 106.0, 107.0, 108.0, 109.0],
            "Low": [95.0, 96.0, 97.0, 98.0, 99.0],
            "Close": [102.0, np.nan, 105.0, 106.0, 107.0],  # row 1 has NaN close -> dropped
            "Volume": [1000, 2000, 3000, 4000, 5000],
        },
        index=dates,
    )

    cleaned = clean_data(raw_df, "TEST.NS")
    # Date 2024-01-02 had NaN close, so it should be dropped (4 rows remaining)
    assert len(cleaned) == 4
    assert list(cleaned.columns) == ["date", "symbol", "open", "high", "low", "close", "volume"]
    assert (cleaned["symbol"] == "TEST.NS").all()
    assert not cleaned["close"].isna().any()

    # Upsert test
    upserted = upsert_prices(cleaned, db_path=test_db)
    assert upserted == 4

    # Upsert again to verify idempotency (INSERT OR REPLACE)
    upserted_again = upsert_prices(cleaned, db_path=test_db)
    assert upserted_again == 4

    rows = db.fetch_all("SELECT * FROM prices WHERE symbol = ?", ("TEST.NS",), db_path=test_db)
    assert len(rows) == 4

    # Mock fetch_history
    with patch("ingest.fetcher.yf.Ticker") as mock_ticker:
        mock_instance = mock_ticker.return_value
        mock_instance.history.return_value = raw_df

        loaded, failed, total_rows = fetch_history(
            symbols=["TEST.NS"],
            years=1,
            db_path=test_db,
        )
        assert loaded == 3  # TEST.NS + ^NSEI + ^INDIAVIX
        assert len(failed) == 0
        assert total_rows == 12  # 4 rows * 3 symbols

def test_no_lookahead_bias(sample_price_history):
    """
    CRITICAL LOOKAHEAD TEST:
    Compute features on full history, then compute again with data
    truncated at past date D. The feature row for date D must be identical.
    """
    stock_df, nifty_df, vix_df = sample_price_history

    # Feature calculation on full 300-day history
    full_features = build_features(
        symbol="RELIANCE.NS",
        price_df=stock_df,
        nifty_df=nifty_df,
        vix_df=vix_df,
    )

    # Pick a date D in the middle (e.g. index 240, well past the 200-day warmup)
    assert len(full_features) > 50
    target_row_idx = 40  # 40th row after warmup
    target_date = full_features.iloc[target_row_idx]["date"]

    # Compute features truncated at target_date
    truncated_features = build_features(
        symbol="RELIANCE.NS",
        as_of_date=target_date,
        price_df=stock_df,
        nifty_df=nifty_df,
        vix_df=vix_df,
    )

    # Compare features at target_date in both sets
    row_full = full_features[full_features["date"] == target_date].iloc[0]
    row_trunc = truncated_features[truncated_features["date"] == target_date].iloc[0]

    feature_cols = [
        "ret_1d",
        "ret_5d",
        "ret_10d",
        "ret_20d",
        "rsi_14",
        "macd_line",
        "macd_signal",
        "macd_hist",
        "bb_pos",
        "atr_ratio",
        "realized_vol_20",
        "vol_ratio",
        "dist_ma_50",
        "dist_ma_200",
        "nifty_ret_1d",
        "nifty_ret_5d",
        "nifty_ret_20d",
        "nifty_above_ma_50",
        "vix_level",
        "vix_change_5d",
        "relative_strength_20d",
    ]

    for col in feature_cols:
        val_full = row_full[col]
        val_trunc = row_trunc[col]
        assert np.isclose(
            val_full, val_trunc, rtol=1e-8, atol=1e-8
        ), f"Feature {col} differed at date {target_date}: full={val_full}, trunc={val_trunc}"

def test_target_next_ret_calculation(sample_price_history):
    """
    CRITICAL TARGET TEST:
    target_next_ret for date D equals close(D+1) / close(D) - 1.
    """
    stock_df, nifty_df, vix_df = sample_price_history

    features = build_features(
        symbol="RELIANCE.NS",
        price_df=stock_df,
        nifty_df=nifty_df,
        vix_df=vix_df,
    )

    # Merge with original price close to verify
    merged = features.merge(
        stock_df[["date", "close"]],
        on="date",
        how="left",
    )

    # Check for all rows except the very last one (where next close doesn't exist)
    for i in range(len(merged) - 1):
        d_close = merged.iloc[i]["close"]
        d_next_close = merged.iloc[i + 1]["close"]
        expected_target = (d_next_close / d_close) - 1.0
        actual_target = merged.iloc[i]["target_next_ret"]

        assert np.isclose(
            actual_target, expected_target, rtol=1e-8, atol=1e-8
        ), f"Target return mismatch at index {i}: actual={actual_target}, expected={expected_target}"

    # Last row target must be NaN
    assert np.isnan(features.iloc[-1]["target_next_ret"])

def test_no_nan_in_feature_columns_after_warmup(sample_price_history):
    """
    Verify that all feature columns have no NaN values after warmup.
    """
    stock_df, nifty_df, vix_df = sample_price_history

    features = build_features(
        symbol="RELIANCE.NS",
        price_df=stock_df,
        nifty_df=nifty_df,
        vix_df=vix_df,
    )

    feature_cols = [
        "ret_1d",
        "ret_5d",
        "ret_10d",
        "ret_20d",
        "rsi_14",
        "macd_line",
        "macd_signal",
        "macd_hist",
        "bb_pos",
        "atr_ratio",
        "realized_vol_20",
        "vol_ratio",
        "dist_ma_50",
        "dist_ma_200",
        "nifty_ret_1d",
        "nifty_ret_5d",
        "nifty_ret_20d",
        "nifty_above_ma_50",
        "vix_level",
        "vix_change_5d",
        "relative_strength_20d",
    ]

    assert not features.empty
    nan_counts = features[feature_cols].isna().sum()
    for col, count in nan_counts.items():
        assert count == 0, f"Column {col} has {count} NaNs after warmup!"

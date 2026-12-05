from typing import Optional
import numpy as np
import pandas as pd

import config
import db

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Computes standard RSI using exponential moving average (Wilder's style).
    Only looks backward.
    """
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """
    Computes Average True Range (ATR) using standard 14-period Wilder smoothing.
    TR = max(H - L, |H - C_prev|, |L - C_prev|)
    """
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return atr

def load_symbol_prices(symbol: str, db_path: Optional[str] = None) -> pd.DataFrame:
    """
    Loads price history for a specific symbol sorted ascending by date.
    """
    conn = db.get_conn(db_path)
    try:
        df = pd.read_sql_query(
            "SELECT date, symbol, open, high, low, close, volume FROM prices WHERE symbol = ? ORDER BY date ASC",
            conn,
            params=(symbol,),
        )
        return df
    finally:
        conn.close()

def build_features(
    symbol: str,
    as_of_date: Optional[str] = None,
    db_path: Optional[str] = None,
    price_df: Optional[pd.DataFrame] = None,
    nifty_df: Optional[pd.DataFrame] = None,
    vix_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Builds technical and contextual market features for a symbol.
    Strictly past-looking:
    - Feature row for date D uses data up to and including date D's close only.
    - target_next_ret for date D is (close(D+1) / close(D)) - 1.
    - target_excess_ret_1d is target_next_ret - nifty_target_next_ret.
    - target_excess_ret_5d is stock 5-day forward return minus nifty 5-day forward return:
      (close(D+5) / close(D) - 1) - (nifty_close(D+5) / nifty_close(D) - 1).
    - If as_of_date is provided, history is truncated to date <= as_of_date before calculations.
    """
    # 1. Load symbol data
    if price_df is not None:
        df = price_df[price_df["symbol"] == symbol].copy()
    else:
        df = load_symbol_prices(symbol, db_path=db_path)

    if df.empty:
        return pd.DataFrame()

    df = df.sort_values("date").reset_index(drop=True)

    if as_of_date is not None:
        df = df[df["date"] <= as_of_date].copy()
        if df.empty:
            return pd.DataFrame()

    # 2. Load benchmark (^NSEI) and VIX (^INDIAVIX)
    if nifty_df is not None:
        ndf = nifty_df.copy()
    else:
        ndf = load_symbol_prices(config.BENCHMARK, db_path=db_path)

    if vix_df is not None:
        vdf = vix_df.copy()
    else:
        vdf = load_symbol_prices("^INDIAVIX", db_path=db_path)

    if as_of_date is not None:
        if not ndf.empty:
            ndf = ndf[ndf["date"] <= as_of_date].copy()
        if not vdf.empty:
            vdf = vdf[vdf["date"] <= as_of_date].copy()

    # 3. Compute stock-specific features
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Returns: 1d, 5d, 10d, 20d
    ret_1d = close.pct_change(1)
    ret_5d = close.pct_change(5)
    ret_10d = close.pct_change(10)
    ret_20d = close.pct_change(20)

    # RSI(14)
    rsi_14 = compute_rsi(close, 14)

    # MACD (12, 26, 9)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal

    # Bollinger Bands (20-day, 2 std) & position
    rolling_20 = close.rolling(20)
    bb_mid = rolling_20.mean()
    bb_std = rolling_20.std(ddof=0)
    bb_upper = bb_mid + (2.0 * bb_std)
    bb_lower = bb_mid - (2.0 * bb_std)
    bb_range = bb_upper - bb_lower
    bb_pos = np.where(bb_range > 1e-8, (close - bb_lower) / bb_range, 0.5)
    bb_pos = pd.Series(bb_pos, index=df.index)

    # ATR(14) / close
    atr_14 = compute_atr(high, low, close, 14)
    atr_ratio = atr_14 / close

    # 20-day realized volatility = annualized std of 1d returns
    realized_vol_20 = ret_1d.rolling(20).std() * np.sqrt(252)

    # Volume ratio = volume / 20-day average volume
    vol_ma_20 = volume.rolling(20).mean()
    vol_ratio = np.where(vol_ma_20 > 0, volume / vol_ma_20, 1.0)
    vol_ratio = pd.Series(vol_ratio, index=df.index)

    # Distance from 50-day and 200-day moving averages
    ma_50 = close.rolling(50).mean()
    ma_200 = close.rolling(200).mean()
    dist_ma_50 = (close / ma_50) - 1.0
    dist_ma_200 = (close / ma_200) - 1.0

    # Targets (training only)
    target_next_ret = (close.shift(-1) / close) - 1.0
    target_5d_ret = (close.shift(-5) / close) - 1.0

    # Assemble stock dataframe
    stock_feat = pd.DataFrame(
        {
            "date": df["date"],
            "symbol": symbol,
            "ret_1d": ret_1d,
            "ret_5d": ret_5d,
            "ret_10d": ret_10d,
            "ret_20d": ret_20d,
            "rsi_14": rsi_14,
            "macd_line": macd_line,
            "macd_signal": macd_signal,
            "macd_hist": macd_hist,
            "bb_pos": bb_pos,
            "atr_ratio": atr_ratio,
            "realized_vol_20": realized_vol_20,
            "vol_ratio": vol_ratio,
            "dist_ma_50": dist_ma_50,
            "dist_ma_200": dist_ma_200,
            "target_next_ret": target_next_ret,
            "_target_5d_ret": target_5d_ret,
        }
    )

    # 4. Compute Nifty features
    if not ndf.empty:
        ndf = ndf.sort_values("date").reset_index(drop=True)
        n_close = ndf["close"]
        n_ret_1d = n_close.pct_change(1)
        n_ret_5d = n_close.pct_change(5)
        n_ret_20d = n_close.pct_change(20)
        n_ma_50 = n_close.rolling(50).mean()
        n_above_ma_50 = (n_close > n_ma_50).astype(float)
        n_target_1d = (n_close.shift(-1) / n_close) - 1.0
        n_target_5d = (n_close.shift(-5) / n_close) - 1.0

        nifty_feat = pd.DataFrame(
            {
                "date": ndf["date"],
                "nifty_ret_1d": n_ret_1d,
                "nifty_ret_5d": n_ret_5d,
                "nifty_ret_20d": n_ret_20d,
                "nifty_above_ma_50": n_above_ma_50,
                "_nifty_target_1d": n_target_1d,
                "_nifty_target_5d": n_target_5d,
            }
        )
        stock_feat = stock_feat.merge(nifty_feat, on="date", how="left")
    else:
        stock_feat["nifty_ret_1d"] = np.nan
        stock_feat["nifty_ret_5d"] = np.nan
        stock_feat["nifty_ret_20d"] = np.nan
        stock_feat["nifty_above_ma_50"] = np.nan
        stock_feat["_nifty_target_1d"] = np.nan
        stock_feat["_nifty_target_5d"] = np.nan

    # 5. Compute India VIX features (including trailing 1-year 80th percentile)
    if not vdf.empty:
        vdf = vdf.sort_values("date").reset_index(drop=True)
        v_close = vdf["close"]
        v_ret_5d = v_close.pct_change(5)  # 5-day change
        # Trailing 252-day 80th percentile of VIX level
        v_p80_1y = v_close.rolling(252, min_periods=50).quantile(0.80)
        v_above_p80 = (v_close > v_p80_1y).astype(float)

        vix_feat = pd.DataFrame(
            {
                "date": vdf["date"],
                "vix_level": v_close,
                "vix_change_5d": v_ret_5d,
                "vix_p80_1y": v_p80_1y,
                "vix_above_p80": v_above_p80,
            }
        )
        stock_feat = stock_feat.merge(vix_feat, on="date", how="left")
    else:
        stock_feat["vix_level"] = np.nan
        stock_feat["vix_change_5d"] = np.nan
        stock_feat["vix_p80_1y"] = np.nan
        stock_feat["vix_above_p80"] = np.nan

    # 6. Relative strength = stock 20d return minus Nifty 20d return
    stock_feat["relative_strength_20d"] = stock_feat["ret_20d"] - stock_feat["nifty_ret_20d"]

    # Compute target excess returns
    stock_feat["target_excess_ret_1d"] = stock_feat["target_next_ret"] - stock_feat["_nifty_target_1d"]
    stock_feat["target_excess_ret_5d"] = stock_feat["_target_5d_ret"] - stock_feat["_nifty_target_5d"]

    # Drop intermediate columns
    stock_feat = stock_feat.drop(columns=["_target_5d_ret", "_nifty_target_1d", "_nifty_target_5d"])

    # 7. Warm-up handling:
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

    stock_feat = stock_feat.dropna(subset=feature_cols).reset_index(drop=True)

    col_order = (
        ["date", "symbol"]
        + feature_cols
        + ["vix_p80_1y", "vix_above_p80"]
        + ["target_next_ret", "target_excess_ret_1d", "target_excess_ret_5d"]
    )
    return stock_feat[col_order]

def add_cross_sectional_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes cross-sectional percentile ranks per date across stocks:
    percentile rank across stocks of ret_5d, ret_20d, rsi_14, vol_ratio,
    realized_vol_20, relative_strength_20d.
    Uses same-date data only, no lookahead.
    Rank is normalized between 0.0 and 1.0 (pct=True).
    """
    if df.empty:
        return df

    df = df.copy()
    rank_cols = {
        "ret_5d": "rank_ret_5d",
        "ret_20d": "rank_ret_20d",
        "rsi_14": "rank_rsi_14",
        "vol_ratio": "rank_volume_ratio",
        "realized_vol_20": "rank_volatility_20d",
        "relative_strength_20d": "rank_rel_strength",
    }

    # Group by date and rank with pct=True
    grouped = df.groupby("date")
    for src_col, target_col in rank_cols.items():
        if src_col in df.columns:
            df[target_col] = grouped[src_col].rank(pct=True)

    return df

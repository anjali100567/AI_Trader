import argparse
import datetime
import logging
import time
from typing import List, Optional, Tuple
import pandas as pd
import yfinance as yf

import config
import db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("ingest.fetcher")

EXTRA_SYMBOLS = ["^NSEI", "^INDIAVIX"]

def clean_data(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Cleans OHLCV DataFrame from yfinance:
    - Normalizes column names to lowercase (open, high, low, close, volume)
    - Drops rows where 'close' is NaN
    - Ensures date format is 'YYYY-MM-DD' string
    - Drops duplicates on ['date', 'symbol']
    - Adds 'symbol' column
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "symbol", "open", "high", "low", "close", "volume"])

    df = df.copy()

    # If yfinance returned a MultiIndex in columns, flatten it
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    # Handle index as date
    if not isinstance(df.index, pd.DatetimeIndex):
        if "Date" in df.columns:
            df["date"] = pd.to_datetime(df["Date"])
        elif "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        else:
            df["date"] = pd.to_datetime(df.index)
    else:
        df["date"] = df.index

    # Strip timezones if present, convert to YYYY-MM-DD string
    if hasattr(df["date"].dt, "tz") and df["date"].dt.tz is not None:
        df["date"] = df["date"].dt.tz_localize(None)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")

    # Rename standard OHLCV columns to lowercase
    rename_map = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    }
    df = df.rename(columns=rename_map)

    # Ensure required columns exist
    for col in ["open", "high", "low", "close", "volume"]:
        if col not in df.columns:
            df[col] = float("nan")

    df["symbol"] = symbol

    # Clean: drop rows with NaN close, remove duplicates
    df = df.dropna(subset=["close"])
    df = df.drop_duplicates(subset=["date", "symbol"])

    # Cast types
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Final column ordering
    cols = ["date", "symbol", "open", "high", "low", "close", "volume"]
    return df[cols].sort_values(by="date").reset_index(drop=True)

def fetch_symbol_with_retry(
    symbol: str,
    period: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    max_retries: int = 3,
    delay: float = 1.0,
) -> pd.DataFrame:
    """
    Downloads historical data for a single symbol with retry mechanism.
    """
    for attempt in range(1, max_retries + 1):
        try:
            ticker = yf.Ticker(symbol)
            if period:
                raw_df = ticker.history(period=period, auto_adjust=True)
            else:
                raw_df = ticker.history(start=start, end=end, auto_adjust=True)

            if raw_df is not None and not raw_df.empty:
                cleaned = clean_data(raw_df, symbol)
                if not cleaned.empty:
                    return cleaned

            logger.warning(
                f"[{symbol}] Attempt {attempt}/{max_retries}: Empty data returned from yfinance."
            )
        except Exception as e:
            logger.error(f"[{symbol}] Attempt {attempt}/{max_retries} failed with error: {e}")

        if attempt < max_retries:
            time.sleep(delay * attempt)

    logger.error(f"[{symbol}] All {max_retries} attempts failed to download data.")
    return pd.DataFrame(columns=["date", "symbol", "open", "high", "low", "close", "volume"])

def upsert_prices(df: pd.DataFrame, db_path: Optional[str] = None) -> int:
    """
    Upserts price records into the 'prices' table using INSERT OR REPLACE.
    Returns the count of rows upserted.
    """
    if df is None or df.empty:
        return 0

    records = df[["date", "symbol", "open", "high", "low", "close", "volume"]].to_dict(
        orient="records"
    )
    conn = db.get_conn(db_path)
    try:
        with conn:
            cur = conn.cursor()
            cur.executemany(
                """
                INSERT OR REPLACE INTO prices (date, symbol, open, high, low, close, volume)
                VALUES (:date, :symbol, :open, :high, :low, :close, :volume)
                """,
                records,
            )
            return len(records)
    finally:
        conn.close()

def fetch_history(
    symbols: Optional[List[str]] = None,
    years: int = 5,
    db_path: Optional[str] = None,
) -> Tuple[int, List[str], int]:
    """
    Downloads daily OHLCV for symbols + BENCHMARK (^NSEI) and ^INDIAVIX for specified years.
    Upserts each symbol's data into the SQLite database.
    Returns (symbols_loaded_count, failed_symbols, total_rows_upserted).
    """
    target_symbols = list(symbols or config.NIFTY50_SYMBOLS)
    for extra in EXTRA_SYMBOLS:
        if extra not in target_symbols:
            target_symbols.append(extra)

    period_str = f"{years}y"
    logger.info(
        f"Starting history fetch for {len(target_symbols)} symbols (period={period_str})."
    )

    db.init_db(db_path)
    successful_symbols = []
    failed_symbols = []
    total_rows = 0

    for idx, sym in enumerate(target_symbols, 1):
        logger.info(f"[{idx}/{len(target_symbols)}] Fetching {sym}...")
        df = fetch_symbol_with_retry(sym, period=period_str)
        if not df.empty:
            rows = upsert_prices(df, db_path=db_path)
            total_rows += rows
            successful_symbols.append(sym)
            logger.info(f"[{sym}] Upserted {rows} rows.")
        else:
            failed_symbols.append(sym)

    return len(successful_symbols), failed_symbols, total_rows

def update_latest(
    symbols: Optional[List[str]] = None,
    days: int = 10,
    db_path: Optional[str] = None,
) -> Tuple[int, List[str], int]:
    """
    Fetches the last N days (default 10) for daily updates and upserts them.
    Returns (symbols_loaded_count, failed_symbols, total_rows_upserted).
    """
    target_symbols = list(symbols or config.NIFTY50_SYMBOLS)
    for extra in EXTRA_SYMBOLS:
        if extra not in target_symbols:
            target_symbols.append(extra)

    period_str = f"{days}d"
    logger.info(
        f"Starting latest update for {len(target_symbols)} symbols (period={period_str})."
    )

    db.init_db(db_path)
    successful_symbols = []
    failed_symbols = []
    total_rows = 0

    for idx, sym in enumerate(target_symbols, 1):
        df = fetch_symbol_with_retry(sym, period=period_str)
        if not df.empty:
            rows = upsert_prices(df, db_path=db_path)
            total_rows += rows
            successful_symbols.append(sym)
        else:
            failed_symbols.append(sym)

    return len(successful_symbols), failed_symbols, total_rows

def main():
    parser = argparse.ArgumentParser(description="Data Ingestion & Price Fetcher for ai-trader")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--backfill",
        action="store_true",
        help="Download 5 years of historical OHLCV data for all symbols and benchmark/VIX.",
    )
    group.add_argument(
        "--update",
        action="store_true",
        help="Download the last 10 days of OHLCV data for daily update.",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=5,
        help="Years to backfill (default: 5).",
    )

    args = parser.parse_args()

    if args.backfill:
        print(f"Executing backfill for {args.years} years...")
        loaded, failed, rows = fetch_history(years=args.years)
        print("\n--- Backfill Summary ---")
        print(f"Symbols successfully loaded: {loaded}")
        print(f"Failed symbols: {failed if failed else 'None'}")
        print(f"Total rows upserted: {rows}")

        # Check date range from DB
        conn = db.get_conn()
        cur = conn.cursor()
        cur.execute("SELECT MIN(date) AS min_date, MAX(date) AS max_date FROM prices")
        res = cur.fetchone()
        conn.close()
        if res:
            print(f"Date range in database: {res['min_date']} to {res['max_date']}")

    elif args.update:
        print("Executing daily update (last 10 days)...")
        loaded, failed, rows = update_latest()
        print("\n--- Update Summary ---")
        print(f"Symbols successfully updated: {loaded}")
        print(f"Failed symbols: {failed if failed else 'None'}")
        print(f"Total rows upserted: {rows}")

if __name__ == "__main__":
    main()

from pathlib import Path
from typing import List, Optional
import logging
import pandas as pd

import config
import db
from features.builder import add_cross_sectional_features, build_features, load_symbol_prices

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("features.store")

FEATURES_PARQUET_PATH = Path(config.BASE_DIR) / "data" / "features.parquet"

def build_all(
    symbols: Optional[List[str]] = None,
    save_parquet: bool = True,
    parquet_path: Optional[str] = None,
    db_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Builds features for all symbols, calculates cross-sectional features,
    and concatenates them into one DataFrame.
    Optionally saves the result to data/features.parquet.
    """
    target_symbols = list(symbols or config.NIFTY50_SYMBOLS)
    out_path = Path(parquet_path) if parquet_path else FEATURES_PARQUET_PATH

    logger.info(f"Loading benchmark and VIX data from DB...")
    nifty_df = load_symbol_prices(config.BENCHMARK, db_path=db_path)
    vix_df = load_symbol_prices("^INDIAVIX", db_path=db_path)

    all_dfs = []
    logger.info(f"Building features for {len(target_symbols)} symbols...")

    for idx, sym in enumerate(target_symbols, 1):
        try:
            feat_df = build_features(
                symbol=sym,
                db_path=db_path,
                nifty_df=nifty_df,
                vix_df=vix_df,
            )
            if not feat_df.empty:
                all_dfs.append(feat_df)
                logger.debug(f"[{idx}/{len(target_symbols)}] {sym}: {len(feat_df)} rows.")
            else:
                logger.warning(f"[{idx}/{len(target_symbols)}] {sym}: 0 rows generated.")
        except Exception as e:
            logger.error(f"Error building features for {sym}: {e}", exc_info=True)

    if not all_dfs:
        logger.warning("No features generated for any symbol.")
        return pd.DataFrame()

    combined_df = pd.concat(all_dfs, ignore_index=True)
    # Sort for deterministic ordering by date and symbol
    combined_df = combined_df.sort_values(by=["date", "symbol"]).reset_index(drop=True)

    # Compute cross-sectional ranks per date
    combined_df = add_cross_sectional_features(combined_df)

    if save_parquet:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        combined_df.to_parquet(out_path, index=False)
        logger.info(f"Successfully saved {len(combined_df)} feature rows to {out_path}")

    return combined_df

if __name__ == "__main__":
    df = build_all()
    print(f"Features built: {df.shape[0]} rows, {df.shape[1]} columns.")

from datetime import datetime
import logging
from typing import Optional, Union
import pandas as pd

import config

logger = logging.getLogger("agent.calendar")

def is_trading_day(date_val: Optional[Union[str, datetime, pd.Timestamp]] = None) -> bool:
    """
    Checks if date_val is a valid NSE trading day:
    - Not a weekend (Saturday=5, Sunday=6)
    - Not in config.NSE_HOLIDAYS list
    If not a trading day, logs a clean message and returns False.
    """
    if date_val is None:
        dt = datetime.now()
    elif isinstance(date_val, str):
        dt = datetime.strptime(date_val, "%Y-%m-%d")
    elif isinstance(date_val, pd.Timestamp):
        dt = date_val.to_pydatetime()
    else:
        dt = date_val

    date_str = dt.strftime("%Y-%m-%d")

    # 1. Weekend check
    if dt.weekday() >= 5:
        day_name = dt.strftime("%A")
        logger.info(f"Calendar check: {date_str} is a weekend ({day_name}). Skipping trading.")
        return False

    # 2. Holiday check
    if date_str in config.NSE_HOLIDAYS:
        logger.info(f"Calendar check: {date_str} is an NSE market holiday. Skipping trading.")
        return False

    return True

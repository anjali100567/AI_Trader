from datetime import datetime, time, timedelta, timezone
import logging
from typing import Optional, Union
import pandas as pd

try:
    from zoneinfo import ZoneInfo
    IST = ZoneInfo("Asia/Kolkata")
except Exception:
    IST = timezone(timedelta(hours=5, minutes=30))

import config

logger = logging.getLogger("agent.calendar")

MARKET_OPEN_IST = time(9, 15, 0)


def now_ist() -> datetime:
    """Returns the current timezone-aware datetime in Asia/Kolkata (IST)."""
    return datetime.now(IST)


def today_ist() -> str:
    """Returns the current YYYY-MM-DD trading date in Asia/Kolkata (IST)."""
    return now_ist().strftime("%Y-%m-%d")


def is_late_decision(trading_date: str, created_dt: datetime) -> bool:
    """
    Returns True if created_dt is strictly after 09:15:00 IST on trading_date
    (or on a later IST date).
    """
    if created_dt.tzinfo is None:
        created_ist = created_dt.replace(tzinfo=IST)
    else:
        created_ist = created_dt.astimezone(IST)

    cutoff_ist = datetime.combine(
        datetime.strptime(trading_date, "%Y-%m-%d").date(),
        MARKET_OPEN_IST,
        tzinfo=IST,
    )
    return created_ist > cutoff_ist


def is_trading_day(date_val: Optional[Union[str, datetime, pd.Timestamp]] = None) -> bool:
    """
    Checks if date_val is a valid NSE trading day:
    - Not a weekend (Saturday=5, Sunday=6)
    - Not in config.NSE_HOLIDAYS list
    Defaults to today's IST date when date_val is None.
    If not a trading day, logs a clean message and returns False.
    """
    if date_val is None:
        dt = now_ist()
    elif isinstance(date_val, str):
        dt = datetime.strptime(date_val, "%Y-%m-%d")
    elif isinstance(date_val, pd.Timestamp):
        dt = date_val.to_pydatetime()
    else:
        dt = date_val

    date_str = dt.strftime("%Y-%m-%d")

    if dt.weekday() >= 5:
        day_name = dt.strftime("%A")
        logger.info(f"Calendar check: {date_str} is a weekend ({day_name}). Skipping trading.")
        return False

    if date_str in config.NSE_HOLIDAYS:
        logger.info(f"Calendar check: {date_str} is an NSE market holiday. Skipping trading.")
        return False

    return True

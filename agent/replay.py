import argparse
from datetime import datetime, timedelta
import logging
from typing import Any, Dict, List, Optional

import config
import db
from agent.calendar import is_trading_day
from agent.decide import run_morning
from agent.execute import get_latest_portfolio_state, run_evening

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("agent.replay")


def iter_trading_days(start_date: str, end_date: str) -> List[str]:
    """
    Yields YYYY-MM-DD dates between start_date and end_date (inclusive)
    that pass agent.calendar.is_trading_day().
    """
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    if start_dt > end_dt:
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")

    days: List[str] = []
    cur = start_dt
    while cur <= end_dt:
        d_str = cur.strftime("%Y-%m-%d")
        if is_trading_day(d_str):
            days.append(d_str)
        cur += timedelta(days=1)
    return days


def replay_range(
    start_date: str,
    end_date: str,
    model_name: Optional[str] = None,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Replays trading days from start_date to end_date (inclusive):
    - Skips weekends and NSE holidays via agent.calendar.is_trading_day.
    - Runs agent.decide.run_morning then agent.execute.run_evening for each trading day.
    - Idempotent: safe to run multiple times without creating duplicate decisions or transactions.
    Returns one summary record per trading day processed.
    """
    db.init_db(db_path)
    trading_days = iter_trading_days(start_date, end_date)
    summaries: List[Dict[str, Any]] = []

    for d_str in trading_days:
        prior_state = get_latest_portfolio_state(d_str, db_path=db_path)
        prev_nav = prior_state["total_value"]

        decisions = run_morning(
            date=d_str,
            model_name=model_name,
            db_path=db_path,
            update_data=False,
        )
        exec_res = run_evening(date=d_str, db_path=db_path)

        mode = config.get_mode_label(d_str)
        if not decisions:
            action = "SKIPPED"
            symbols_str = "-"
        else:
            buy_syms = [d["symbol"] for d in decisions if d["action"] == "BUY"]
            if buy_syms:
                action = "BUY"
                symbols_str = ",".join(buy_syms)
            else:
                action = decisions[0]["action"]
                symbols_str = decisions[0]["symbol"]

        nav = float(exec_res["total_value"]) if exec_res and "total_value" in exec_res else prev_nav
        daily_ret = (nav / prev_nav) - 1.0 if prev_nav > 0 else 0.0

        summary = {
            "date": d_str,
            "mode": mode,
            "action": action,
            "symbols": symbols_str,
            "daily_return": daily_ret,
            "nav": nav,
        }
        summaries.append(summary)

        print(
            f"{d_str} [{mode}] | {action:<8} | {symbols_str:<40} | "
            f"{daily_ret:>+7.2%} | ₹{nav:>10,.2f}"
        )

    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Idempotent Paper-Trading Replay Runner")
    parser.add_argument("--start", required=True, type=str, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, type=str, help="End date (YYYY-MM-DD)")
    parser.add_argument("--model", default=None, type=str, help="Model artifact name or version")
    args = parser.parse_args()

    replay_range(start_date=args.start, end_date=args.end, model_name=args.model)

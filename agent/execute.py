import argparse
import logging
from typing import Any, Dict, List, Optional
import pandas as pd

import config
import db
from agent.calendar import is_trading_day, today_ist

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("agent.execute")


def get_latest_portfolio_state(
    date_str: str,
    db_path: Optional[str] = None,
    starting_cash: float = config.STARTING_CASH,
) -> Dict[str, float]:
    """
    Retrieves the most recent portfolio state strictly before date_str.
    If no prior state exists, initializes with starting_cash and base nifty value.
    """
    conn = db.get_conn(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM portfolio_daily WHERE date < ? ORDER BY date DESC LIMIT 1",
            (date_str,),
        )
        row = cur.fetchone()
        if row:
            return {
                "cash": float(row["cash"]),
                "holdings_value": float(row["holdings_value"]),
                "total_value": float(row["total_value"]),
                "nifty_value": float(row["nifty_value"]),
            }
        return {
            "cash": starting_cash,
            "holdings_value": 0.0,
            "total_value": starting_cash,
            "nifty_value": starting_cash,
        }
    finally:
        conn.close()


def get_base_nifty_price(
    today_str: Optional[str] = None,
    db_path: Optional[str] = None,
) -> float:
    """
    Fetches the Nifty closing price on the portfolio's first day (earliest date in
    portfolio_daily, or today_str if portfolio_daily has no earlier rows).
    """
    conn = db.get_conn(db_path)
    try:
        cur = conn.cursor()
        cur.execute("SELECT MIN(date) AS first_date FROM portfolio_daily")
        row = cur.fetchone()
        first_date = row["first_date"] if row and row["first_date"] else None

        if first_date and (today_str is None or first_date <= today_str):
            base_date = first_date
        else:
            base_date = today_str

        if base_date:
            cur.execute(
                "SELECT close FROM prices WHERE symbol = ? AND date = ?",
                (config.BENCHMARK, base_date),
            )
            p_row = cur.fetchone()
            if p_row and p_row["close"] is not None:
                return float(p_row["close"])

            cur.execute(
                "SELECT close FROM prices WHERE symbol = ? AND date <= ? ORDER BY date DESC LIMIT 1",
                (config.BENCHMARK, base_date),
            )
            p_row = cur.fetchone()
            if p_row and p_row["close"] is not None:
                return float(p_row["close"])

        cur.execute(
            "SELECT close FROM prices WHERE symbol = ? ORDER BY date ASC LIMIT 1",
            (config.BENCHMARK,),
        )
        fallback_row = cur.fetchone()
        return float(fallback_row["close"]) if fallback_row else 20000.0
    finally:
        conn.close()


def migrate_nifty_rebase(
    db_path: Optional[str] = None,
    starting_cash: float = config.STARTING_CASH,
) -> int:
    """
    Safely migrates existing portfolio_daily rows so nifty_value equals
    starting_cash on the portfolio's first day and scales by Nifty's close ratio
    on all subsequent days. Idempotent. Returns number of rows updated.
    """
    db.init_db(db_path)
    conn = db.get_conn(db_path)
    try:
        cur = conn.cursor()
        cur.execute("SELECT date FROM portfolio_daily ORDER BY date ASC")
        dates = [r["date"] for r in cur.fetchall()]
        if not dates:
            return 0

        first_date = dates[0]
        cur.execute(
            "SELECT close FROM prices WHERE symbol = ? AND date <= ? ORDER BY date DESC LIMIT 1",
            (config.BENCHMARK, first_date),
        )
        base_row = cur.fetchone()
        if not base_row or base_row["close"] is None or float(base_row["close"]) <= 0:
            logger.warning(f"Cannot rebase portfolio_daily: missing Nifty close on {first_date}.")
            return 0

        base_close = float(base_row["close"])
        updated = 0

        with conn:
            for d in dates:
                if d == first_date:
                    rebased_val = float(starting_cash)
                else:
                    cur.execute(
                        "SELECT close FROM prices WHERE symbol = ? AND date <= ? ORDER BY date DESC LIMIT 1",
                        (config.BENCHMARK, d),
                    )
                    d_row = cur.fetchone()
                    if not d_row or d_row["close"] is None:
                        continue
                    rebased_val = float(starting_cash) * (float(d_row["close"]) / base_close)

                conn.execute(
                    "UPDATE portfolio_daily SET nifty_value = ? WHERE date = ?",
                    (rebased_val, d),
                )
                updated += 1

        logger.info(f"Migrated nifty_value rebase across {updated} portfolio_daily rows (base date: {first_date}).")
        return updated
    finally:
        conn.close()


def _prices_exist_for_date(
    date_str: str,
    buy_decisions: List[Any],
    db_path: Optional[str] = None,
) -> bool:
    """
    Checks whether required price bars exist for date_str before settling:
    - If there are BUY decisions, every BUY symbol must have valid open and close on date_str.
    - For NO_TRADE days, prices must contain at least one bar (benchmark or stock) on date_str.
    """
    if buy_decisions:
        for dec in buy_decisions:
            sym = dec["symbol"]
            price_row = db.fetch_one(
                "SELECT open, close FROM prices WHERE symbol = ? AND date = ?",
                (sym, date_str),
                db_path=db_path,
            )
            if (
                not price_row
                or price_row["open"] is None
                or price_row["close"] is None
                or float(price_row["open"]) <= 0
                or float(price_row["close"]) <= 0
            ):
                logger.warning(
                    f"Price bar missing or invalid for {sym} on {date_str}; "
                    "leaving day unsettled to avoid partial data."
                )
                return False
        return True

    # NO_TRADE day: verify day's market prices have been ingested
    any_bar = db.fetch_one(
        "SELECT 1 AS ok FROM prices WHERE date = ? LIMIT 1",
        (date_str,),
        db_path=db_path,
    )
    if not any_bar:
        logger.warning(f"No price bars present for {date_str} yet; leaving NO_TRADE day pending.")
        return False
    return True


def _settle_single_date(
    date_str: str,
    db_path: Optional[str] = None,
    fee_pct: float = config.FEE_PCT,
    slippage_pct: float = config.SLIPPAGE_PCT,
    starting_cash: float = config.STARTING_CASH,
) -> Optional[Dict[str, Any]]:
    """
    Idempotently settles a single trading date if its decisions and price bars exist.
    Returns None if price bars are missing (leaving DB untouched).
    """
    mode = config.get_mode_label(date_str)

    if not is_trading_day(date_str):
        logger.info(f"Settlement skipped: {date_str} is not an active trading day.")
        return None

    decisions = db.fetch_all(
        "SELECT * FROM decisions WHERE date = ?",
        (date_str,),
        db_path=db_path,
    )
    if not decisions:
        logger.warning(f"No decisions found for {date_str}. Run morning decide first.")
        return None

    existing_pf = db.fetch_one(
        "SELECT * FROM portfolio_daily WHERE date = ?",
        (date_str,),
        db_path=db_path,
    )
    existing_txs = db.fetch_all(
        "SELECT * FROM transactions WHERE date = ?",
        (date_str,),
        db_path=db_path,
    )
    if existing_pf:
        logger.info(f"[{mode}] Portfolio already executed for {date_str}. Skipping re-execution.")
        prior_state = get_latest_portfolio_state(date_str, db_path=db_path, starting_cash=starting_cash)
        return {
            "date": date_str,
            "mode": mode,
            "total_value": float(existing_pf["total_value"]),
            "day_pnl": float(existing_pf["total_value"]) - prior_state["total_value"],
            "nifty_value": float(existing_pf["nifty_value"]),
            "transactions": [dict(t) for t in existing_txs],
        }

    buy_decisions = [d for d in decisions if d["action"] == "BUY"]

    # Ensure required price bars exist before mutating DB
    if not existing_txs and not _prices_exist_for_date(date_str, buy_decisions, db_path=db_path):
        return None

    prior_state = get_latest_portfolio_state(date_str, db_path=db_path, starting_cash=starting_cash)
    current_cash = prior_state["total_value"]
    base_nifty = get_base_nifty_price(today_str=date_str, db_path=db_path)

    conn = db.get_conn(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT close FROM prices WHERE symbol = ? AND date <= ? ORDER BY date DESC LIMIT 1",
            (config.BENCHMARK, date_str),
        )
        nifty_row = cur.fetchone()
        today_nifty_close = float(nifty_row["close"]) if nifty_row else base_nifty
    finally:
        conn.close()

    today_nifty_value = (
        float(starting_cash) * (today_nifty_close / base_nifty)
        if base_nifty > 0
        else float(starting_cash)
    )

    total_day_pnl = 0.0
    transactions_created: List[Dict[str, Any]] = []

    if buy_decisions and not existing_txs:
        for dec in buy_decisions:
            dec_id = dec["id"]
            sym = dec["symbol"]
            weight = float(dec["tokens"])
            alloc_capital = current_cash * weight

            price_row = db.fetch_one(
                "SELECT open, close FROM prices WHERE symbol = ? AND date = ?",
                (sym, date_str),
                db_path=db_path,
            )

            raw_open = float(price_row["open"])
            raw_close = float(price_row["close"])

            entry_price = raw_open * (1.0 + slippage_pct)
            exit_price = raw_close * (1.0 - slippage_pct)

            qty = alloc_capital / entry_price
            entry_val = qty * entry_price
            exit_val = qty * exit_price

            entry_fee = entry_val * fee_pct
            exit_fee = exit_val * fee_pct
            total_fees = entry_fee + exit_fee

            trade_pnl = exit_val - entry_val - total_fees
            trade_pnl_pct = trade_pnl / entry_val if entry_val > 0 else 0.0
            total_day_pnl += trade_pnl

            outcome = "WIN" if trade_pnl > 0 else "LOSS"

            tx_row = {
                "decision_id": dec_id,
                "date": date_str,
                "symbol": sym,
                "side": "BUY",
                "qty": qty,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "fees": total_fees,
                "pnl": trade_pnl,
                "pnl_pct": trade_pnl_pct,
            }
            tx_id = db.insert_row("transactions", tx_row, db_path=db_path)
            tx_row["id"] = tx_id
            transactions_created.append(tx_row)

            conn = db.get_conn(db_path)
            try:
                with conn:
                    conn.execute(
                        """
                        UPDATE decisions
                        SET outcome = ?, realized_pnl = ?, realized_ret = ?
                        WHERE id = ?
                        """,
                        (outcome, trade_pnl, trade_pnl_pct, dec_id),
                    )
            finally:
                conn.close()

            logger.info(
                f"[{mode}] Executed {sym}: Entry={entry_price:.2f}, Exit={exit_price:.2f}, "
                f"PnL=₹{trade_pnl:.2f} ({trade_pnl_pct:.2%}) [{outcome}]"
            )
    elif existing_txs:
        transactions_created = [dict(t) for t in existing_txs]
        total_day_pnl = sum(float(t["pnl"]) for t in existing_txs)

    new_total_value = current_cash + total_day_pnl

    portfolio_record = {
        "date": date_str,
        "cash": new_total_value,
        "holdings_value": 0.0,
        "total_value": new_total_value,
        "nifty_value": today_nifty_value,
    }

    conn = db.get_conn(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO portfolio_daily (date, cash, holdings_value, total_value, nifty_value)
                VALUES (:date, :cash, :holdings_value, :total_value, :nifty_value)
                """,
                portfolio_record,
            )
    finally:
        conn.close()

    logger.info(
        f"[{mode}] Portfolio snapshot for {date_str}: Total NAV=₹{new_total_value:,.2f} "
        f"(Day PnL: ₹{total_day_pnl:+,.2f}) | Nifty Benchmark=₹{today_nifty_value:,.2f}"
    )

    return {
        "date": date_str,
        "mode": mode,
        "total_value": new_total_value,
        "day_pnl": total_day_pnl,
        "nifty_value": today_nifty_value,
        "transactions": transactions_created,
    }


def get_pending_decision_dates(
    up_to_date: str,
    db_path: Optional[str] = None,
) -> List[str]:
    """
    Returns distinct decision dates <= up_to_date that do not yet have a
    portfolio_daily row, ordered chronologically.
    """
    rows = db.fetch_all(
        """
        SELECT DISTINCT d.date AS d_date
        FROM decisions d
        LEFT JOIN portfolio_daily p ON d.date = p.date
        WHERE p.date IS NULL AND d.date <= ?
        ORDER BY d.date ASC
        """,
        (up_to_date,),
        db_path=db_path,
    )
    return [r["d_date"] for r in rows]


def run_evening(
    date: Optional[str] = None,
    db_path: Optional[str] = None,
    fee_pct: float = config.FEE_PCT,
    slippage_pct: float = config.SLIPPAGE_PCT,
    starting_cash: float = config.STARTING_CASH,
) -> Dict[str, Any]:
    """
    Evening execution engine (IST-aware, idempotent, with catch-up):
    1. Resolves target_date using IST (Asia/Kolkata) when date is None.
    2. Finds ALL pending decision dates <= target_date missing from portfolio_daily.
    3. Settles each pending date chronologically if its price bars exist (stopping
       without partial writes if a day's price bars are missing).
    4. Returns the settlement summary for target_date (or last settled date if
       catching up), including `settled_dates`.
    """
    today_str = date or today_ist()
    db.init_db(db_path)

    pending_dates = get_pending_decision_dates(today_str, db_path=db_path)
    if not pending_dates and not is_trading_day(today_str):
        logger.info(f"Evening execute skipped: {today_str} is not an active trading day.")
        return {}

    settled_results: List[Dict[str, Any]] = []
    for pending_d in pending_dates:
        res = _settle_single_date(
            pending_d,
            db_path=db_path,
            fee_pct=fee_pct,
            slippage_pct=slippage_pct,
            starting_cash=starting_cash,
        )
        if res is None:
            # Stop sequential catch-up if price bars for pending_d are missing
            # so later dates don't settle with stale cash state.
            if is_trading_day(pending_d):
                break
        else:
            settled_results.append(res)

    settled_dates = [r["date"] for r in settled_results]
    for r in settled_results:
        if r["date"] == today_str:
            r["settled_dates"] = settled_dates
            return r

    # If today_str was already settled previously, return its existing snapshot idempotently
    if is_trading_day(today_str):
        existing_pf = db.fetch_one(
            "SELECT * FROM portfolio_daily WHERE date = ?",
            (today_str,),
            db_path=db_path,
        )
        if existing_pf:
            existing_res = _settle_single_date(
                today_str,
                db_path=db_path,
                fee_pct=fee_pct,
                slippage_pct=slippage_pct,
                starting_cash=starting_cash,
            )
            if existing_res:
                existing_res["settled_dates"] = settled_dates
                return existing_res

    if settled_results:
        last_res = settled_results[-1]
        last_res["settled_dates"] = settled_dates
        return last_res

    return {}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live Evening Execution Engine")
    parser.add_argument("--date", type=str, default=None, help="Trading date in YYYY-MM-DD (IST)")
    args = parser.parse_args()

    res = run_evening(date=args.date)
    if res:
        mode = res.get("mode", config.get_mode_label(res["date"]))
        print(f"\n--- Evening Execution Summary ({res['date']} [{mode}]) ---")
        if res.get("settled_dates"):
            print(f"Settled Dates: {', '.join(res['settled_dates'])}")
        print(f"Total Portfolio Value: ₹{res['total_value']:,.2f} (Day PnL: ₹{res.get('day_pnl', 0.0):+,.2f})")
        print(f"Nifty Benchmark Value: ₹{res['nifty_value']:,.2f}")
        print(f"Executed Transactions: {len(res.get('transactions', []))}")

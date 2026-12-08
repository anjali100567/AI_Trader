import argparse
from datetime import datetime
import logging
from typing import Any, Dict, List, Optional
import pandas as pd

import config
import db
from agent.calendar import is_trading_day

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

            # Fallback to nearest prior Nifty close on or before base_date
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


def run_evening(
    date: Optional[str] = None,
    db_path: Optional[str] = None,
    fee_pct: float = config.FEE_PCT,
    slippage_pct: float = config.SLIPPAGE_PCT,
    starting_cash: float = config.STARTING_CASH,
) -> Dict[str, Any]:
    """
    Evening execution engine:
    1. Checks calendar.
    2. Loads decisions for the date.
    3. Idempotency check: if portfolio_daily already exists for today_str, returns existing state.
    4. If NO_TRADE, carries forward previous cash and portfolio value, updates rebased nifty_value.
    5. For BUY decisions:
       - Fetches today's actual open and close from prices table.
       - Buys at open (adjusted for slippage + fees), sells at close (adjusted for slippage + fees).
       - Inserts into transactions table linked by decision_id.
       - Computes realized PnL and updates decisions outcome ('WIN'/'LOSS') and reflection.
    6. Saves updated portfolio state to portfolio_daily table with nifty_value rebased
       to starting_cash on the portfolio's first day.
    """
    today_str = date or datetime.now().strftime("%Y-%m-%d")
    mode = config.get_mode_label(today_str)

    if not is_trading_day(today_str):
        logger.info(f"Evening execute skipped: {today_str} is not an active trading day.")
        return {}

    db.init_db(db_path)
    decisions = db.fetch_all(
        "SELECT * FROM decisions WHERE date = ?",
        (today_str,),
        db_path=db_path
    )

    if not decisions:
        logger.warning(f"No decisions found for {today_str}. Run morning decide first.")
        return {}

    # Strict idempotency: if portfolio_daily snapshot already exists for today_str,
    # avoid duplicate transactions or overwriting state.
    existing_pf = db.fetch_one(
        "SELECT * FROM portfolio_daily WHERE date = ?",
        (today_str,),
        db_path=db_path,
    )
    existing_txs = db.fetch_all(
        "SELECT * FROM transactions WHERE date = ?",
        (today_str,),
        db_path=db_path,
    )
    if existing_pf:
        logger.info(f"[{mode}] Portfolio already executed for {today_str}. Skipping re-execution.")
        prior_state = get_latest_portfolio_state(today_str, db_path=db_path, starting_cash=starting_cash)
        return {
            "date": today_str,
            "mode": mode,
            "total_value": float(existing_pf["total_value"]),
            "day_pnl": float(existing_pf["total_value"]) - prior_state["total_value"],
            "nifty_value": float(existing_pf["nifty_value"]),
            "transactions": [dict(t) for t in existing_txs],
        }

    # Get prior portfolio state
    prior_state = get_latest_portfolio_state(today_str, db_path=db_path, starting_cash=starting_cash)
    current_cash = prior_state["total_value"]  # previous total value is all cash at open
    base_nifty = get_base_nifty_price(today_str=today_str, db_path=db_path)

    # Fetch today's (or most recent prior) Nifty close to calculate benchmark rebased value
    conn = db.get_conn(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT close FROM prices WHERE symbol = ? AND date <= ? ORDER BY date DESC LIMIT 1",
            (config.BENCHMARK, today_str),
        )
        nifty_row = cur.fetchone()
        today_nifty_close = float(nifty_row["close"]) if nifty_row else base_nifty
    finally:
        conn.close()

    today_nifty_value = float(starting_cash) * (today_nifty_close / base_nifty) if base_nifty > 0 else float(starting_cash)

    buy_decisions = [d for d in decisions if d["action"] == "BUY"]
    total_day_pnl = 0.0
    transactions_created = []

    if buy_decisions and not existing_txs:
        for dec in buy_decisions:
            dec_id = dec["id"]
            sym = dec["symbol"]
            weight = float(dec["tokens"])
            alloc_capital = current_cash * weight

            price_row = db.fetch_one(
                "SELECT open, close FROM prices WHERE symbol = ? AND date = ?",
                (sym, today_str),
                db_path=db_path,
            )

            if not price_row or not price_row["open"] or not price_row["close"]:
                logger.warning(f"No price data found for {sym} on {today_str}. Skipping execution.")
                continue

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
                "date": today_str,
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

            # Update decision with structured outcome, realized_pnl, and realized_ret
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
        "date": today_str,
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
        f"[{mode}] Portfolio snapshot for {today_str}: Total NAV=₹{new_total_value:,.2f} "
        f"(Day PnL: ₹{total_day_pnl:+,.2f}) | Nifty Benchmark=₹{today_nifty_value:,.2f}"
    )

    return {
        "date": today_str,
        "mode": mode,
        "total_value": new_total_value,
        "day_pnl": total_day_pnl,
        "nifty_value": today_nifty_value,
        "transactions": transactions_created,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live Evening Execution Engine")
    parser.add_argument("--date", type=str, default=None, help="Trading date in YYYY-MM-DD")
    args = parser.parse_args()

    res = run_evening(date=args.date)
    if res:
        mode = res.get("mode", config.get_mode_label(res["date"]))
        print(f"\n--- Evening Execution Summary ({res['date']} [{mode}]) ---")
        print(f"Total Portfolio Value: ₹{res['total_value']:,.2f} (Day PnL: ₹{res.get('day_pnl', 0.0):+,.2f})")
        print(f"Nifty Benchmark Value: ₹{res['nifty_value']:,.2f}")
        print(f"Executed Transactions: {len(res.get('transactions', []))}")

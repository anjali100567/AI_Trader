import json
import numpy as np
import pandas as pd
import pytest

import config
import db
from agent.calendar import is_trading_day
from agent.decide import run_morning
from agent.execute import migrate_nifty_rebase, run_evening
from agent.replay import replay_range
from dashboard.data import label_replay_dates

@pytest.fixture
def isolated_live_db(tmp_path):
    """
    Creates an isolated test database with necessary initial price records
    for 300 business days to test live decision and execution engines.
    """
    test_db = str(tmp_path / "live_test.db")
    db.init_db(test_db)

    dates = pd.date_range(end="2026-12-04", periods=300, freq="B").strftime("%Y-%m-%d")

    # Generate benchmark prices (with a clear 50-day upward trend)
    nifty_close = 20000.0 * np.cumprod(1 + np.full(len(dates), 0.0005))
    nifty_df = pd.DataFrame(
        {
            "date": dates,
            "symbol": config.BENCHMARK,
            "open": nifty_close * 0.999,
            "high": nifty_close * 1.005,
            "low": nifty_close * 0.995,
            "close": nifty_close,
            "volume": 10000000.0,
        }
    )

    # Generate VIX (low, well below 80th pct)
    vix_df = pd.DataFrame(
        {
            "date": dates,
            "symbol": "^INDIAVIX",
            "open": 13.0,
            "high": 13.5,
            "low": 12.5,
            "close": 13.0,
            "volume": 0.0,
        }
    )

    # Generate stock prices for all 50 symbols
    stock_dfs = [nifty_df, vix_df]
    for sym in config.NIFTY50_SYMBOLS:
        stk_close = 1000.0 * np.cumprod(1 + np.random.normal(0.0005, 0.01, len(dates)))
        sdf = pd.DataFrame(
            {
                "date": dates,
                "symbol": sym,
                "open": stk_close * 0.998,
                "high": stk_close * 1.015,
                "low": stk_close * 0.985,
                "close": stk_close,
                "volume": 2000000.0,
            }
        )
        stock_dfs.append(sdf)

    all_prices = pd.concat(stock_dfs, ignore_index=True)
    conn = db.get_conn(test_db)
    all_prices.to_sql("prices", conn, if_exists="append", index=False)
    conn.close()

    return test_db, dates

def test_decide_twice_no_duplicates(isolated_live_db):
    """
    Test: Running decide twice on the same date creates no duplicate rows.
    """
    test_db, dates = isolated_live_db
    target_date = dates[-1]

    # Run morning once
    res1 = run_morning(date=target_date, db_path=test_db, update_data=False)
    assert len(res1) > 0

    count1 = db.fetch_one("SELECT COUNT(*) AS c FROM decisions WHERE date = ?", (target_date,), db_path=test_db)["c"]

    # Run morning second time
    res2 = run_morning(date=target_date, db_path=test_db, update_data=False)
    assert len(res2) == len(res1)

    count2 = db.fetch_one("SELECT COUNT(*) AS c FROM decisions WHERE date = ?", (target_date,), db_path=test_db)["c"]
    assert count1 == count2, "Duplicate decisions inserted on identical date run!"

def test_no_trade_day_leaves_portfolio_unchanged(isolated_live_db):
    """
    Test: A NO_TRADE day leaves portfolio total value completely unchanged.
    """
    test_db, dates = isolated_live_db
    target_date = dates[-1]

    # Manually insert a NO_TRADE decision
    dec_row = {
        "date": target_date,
        "symbol": "CASH",
        "action": "NO_TRADE",
        "tokens": 0.0,
        "predicted_return": 0.0,
        "rank_pct": 0.0,
        "reasoning": "Market closed or low conviction",
        "model_version": "v2_test",
        "features_json": "{}",
        "reflection": "",
        "created_at": "2026-11-22T09:00:00",
    }
    db.insert_row("decisions", dec_row, db_path=test_db)

    # Initial portfolio state
    init_cash = 100000.0
    res = run_evening(date=target_date, db_path=test_db, starting_cash=init_cash)

    assert res["total_value"] == init_cash
    assert res["day_pnl"] == 0.0
    assert len(res["transactions"]) == 0

def test_pnl_matches_hand_calculated_example_with_fees(isolated_live_db):
    """
    Test: Realized PnL matches an exact hand-calculated formula with fees and slippage.
    """
    test_db, dates = isolated_live_db
    target_date = dates[-1]

    # Insert a specific BUY decision for RELIANCE.NS
    sym = "RELIANCE.NS"
    dec_row = {
        "date": target_date,
        "symbol": sym,
        "action": "BUY",
        "tokens": 0.40,  # 40% allocation
        "predicted_return": 0.02,
        "rank_pct": 0.95,
        "reasoning": "High conviction breakout",
        "model_version": "v2_test",
        "features_json": "{}",
        "reflection": "",
        "created_at": "2026-11-22T09:00:00",
    }
    dec_id = db.insert_row("decisions", dec_row, db_path=test_db)

    # Update RELIANCE price on target_date to fixed numbers
    conn = db.get_conn(test_db)
    with conn:
        conn.execute(
            "UPDATE prices SET open = 1000.0, close = 1050.0 WHERE symbol = ? AND date = ?",
            (sym, target_date),
        )
    conn.close()

    starting_cash = 100000.0
    alloc_cash = starting_cash * 0.40  # 40,000

    fee_pct = config.FEE_PCT           # 0.0005
    slippage_pct = config.SLIPPAGE_PCT # 0.00025

    # Hand calculation:
    raw_open = 1000.0
    raw_close = 1050.0
    entry_price = raw_open * (1.0 + slippage_pct)   # 1000 * 1.00025 = 1000.25
    exit_price = raw_close * (1.0 - slippage_pct)    # 1050 * (1 - 0.00025) = 1049.7375

    qty = alloc_cash / entry_price
    entry_val = qty * entry_price
    exit_val = qty * exit_price
    entry_fee = entry_val * fee_pct
    exit_fee = exit_val * fee_pct
    total_fees = entry_fee + exit_fee
    expected_pnl = exit_val - entry_val - total_fees
    expected_pnl_pct = expected_pnl / entry_val

    # Execute
    res = run_evening(date=target_date, db_path=test_db, starting_cash=starting_cash)

    txs = res["transactions"]
    assert len(txs) == 1
    actual_tx = txs[0]

    assert np.isclose(actual_tx["entry_price"], entry_price, rtol=1e-5)
    assert np.isclose(actual_tx["exit_price"], exit_price, rtol=1e-5)
    assert np.isclose(actual_tx["fees"], total_fees, rtol=1e-5)
    assert np.isclose(actual_tx["pnl"], expected_pnl, rtol=1e-5)
    assert np.isclose(actual_tx["pnl_pct"], expected_pnl_pct, rtol=1e-5)

    # Check decision updated with outcome, realized_pnl, and realized_ret columns
    saved_dec = db.fetch_one("SELECT * FROM decisions WHERE id = ?", (dec_id,), db_path=test_db)
    assert saved_dec["outcome"] == "WIN"
    assert np.isclose(saved_dec["realized_pnl"], expected_pnl, rtol=1e-5)
    assert np.isclose(saved_dec["realized_ret"], expected_pnl_pct, rtol=1e-5)
    assert saved_dec["reflection"] == ""

def test_decisions_only_use_data_up_to_previous_close(isolated_live_db):
    """
    Test: Decision engine strictly uses prices up to date < target_date.
    Modifying the target_date price in the DB has zero impact on morning decisions.
    """
    test_db, dates = isolated_live_db
    target_date = dates[-1]

    # Run morning decisions with baseline data
    decisions_orig = run_morning(date=target_date, db_path=test_db, update_data=False)

    # Now clear decisions table
    conn = db.get_conn(test_db)
    with conn:
        conn.execute("DELETE FROM decisions")
        # Severely alter target_date's prices (e.g. 10x price spike or drop on target_date)
        conn.execute("UPDATE prices SET open = 99999.0, close = 99999.0 WHERE date = ?", (target_date,))
    conn.close()

    # Re-run morning decisions
    decisions_after = run_morning(date=target_date, db_path=test_db, update_data=False)

    assert len(decisions_orig) == len(decisions_after)
    for d1, d2 in zip(decisions_orig, decisions_after):
        assert d1["action"] == d2["action"]
        assert d1["symbol"] == d2["symbol"]
        assert np.isclose(d1["predicted_return"], d2["predicted_return"], atol=1e-6)


def test_nifty_value_rebased_to_portfolio_first_day_and_migrated(isolated_live_db):
    """
    Test: nifty_value in portfolio_daily equals STARTING_CASH on the portfolio's
    first day and scales by Nifty's close ratio on subsequent days.
    Also verifies migrate_nifty_rebase safely fixes un-rebased rows.
    """
    test_db, dates = isolated_live_db
    day1 = dates[-2]
    day2 = dates[-1]
    starting_cash = 100000.0

    # Set exact Nifty closes for day1 and day2
    conn = db.get_conn(test_db)
    with conn:
        conn.execute(
            "UPDATE prices SET close = 25000.0 WHERE symbol = ? AND date = ?",
            (config.BENCHMARK, day1),
        )
        conn.execute(
            "UPDATE prices SET close = 25500.0 WHERE symbol = ? AND date = ?",
            (config.BENCHMARK, day2),
        )
    conn.close()

    for d in (day1, day2):
        db.insert_row(
            "decisions",
            {
                "date": d,
                "symbol": "CASH",
                "action": "NO_TRADE",
                "tokens": 0.0,
                "predicted_return": 0.0,
                "rank_pct": 0.0,
                "reasoning": "Test NO_TRADE",
                "model_version": "v2_test",
                "features_json": "{}",
                "reflection": "",
                "created_at": "2026-12-05T08:00:00",
            },
            db_path=test_db,
        )

    res1 = run_evening(date=day1, db_path=test_db, starting_cash=starting_cash)
    res2 = run_evening(date=day2, db_path=test_db, starting_cash=starting_cash)

    assert np.isclose(res1["nifty_value"], starting_cash)
    expected_day2_nifty = starting_cash * (25500.0 / 25000.0)  # 102000.0
    assert np.isclose(res2["nifty_value"], expected_day2_nifty)

    # Corrupt nifty_value to simulate old un-rebased rows, then migrate
    conn = db.get_conn(test_db)
    with conn:
        conn.execute("UPDATE portfolio_daily SET nifty_value = 129761.63 WHERE date = ?", (day1,))
        conn.execute("UPDATE portfolio_daily SET nifty_value = 132356.86 WHERE date = ?", (day2,))
    conn.close()

    updated = migrate_nifty_rebase(db_path=test_db, starting_cash=starting_cash)
    assert updated == 2

    row1 = db.fetch_one("SELECT nifty_value FROM portfolio_daily WHERE date = ?", (day1,), db_path=test_db)
    row2 = db.fetch_one("SELECT nifty_value FROM portfolio_daily WHERE date = ?", (day2,), db_path=test_db)
    assert np.isclose(row1["nifty_value"], starting_cash)
    assert np.isclose(row2["nifty_value"], expected_day2_nifty)


def test_replay_script_idempotent_and_labels_replay(isolated_live_db):
    """
    Test: replay_range skips weekends/holidays, runs decide+execute idempotently
    across multiple days, and labels dates before LIVE_START_DATE as 'replay'.
    """
    test_db, dates = isolated_live_db
    start_d = dates[-3]
    end_d = dates[-1]

    # Run replay twice
    s1 = replay_range(start_date=start_d, end_date=end_d, db_path=test_db)
    dec_count_1 = db.fetch_one("SELECT COUNT(*) AS c FROM decisions", db_path=test_db)["c"]
    tx_count_1 = db.fetch_one("SELECT COUNT(*) AS c FROM transactions", db_path=test_db)["c"]
    pf_count_1 = db.fetch_one("SELECT COUNT(*) AS c FROM portfolio_daily", db_path=test_db)["c"]

    s2 = replay_range(start_date=start_d, end_date=end_d, db_path=test_db)
    dec_count_2 = db.fetch_one("SELECT COUNT(*) AS c FROM decisions", db_path=test_db)["c"]
    tx_count_2 = db.fetch_one("SELECT COUNT(*) AS c FROM transactions", db_path=test_db)["c"]
    pf_count_2 = db.fetch_one("SELECT COUNT(*) AS c FROM portfolio_daily", db_path=test_db)["c"]

    assert len(s1) == len(s2) == 3
    assert dec_count_1 == dec_count_2
    assert tx_count_1 == tx_count_2
    assert pf_count_1 == pf_count_2 == 3

    # Verify mode labeling relative to LIVE_START_DATE
    assert config.get_mode_label("2026-12-04") == "replay"
    assert config.get_mode_label(config.LIVE_START_DATE) == "live"
    labeled = label_replay_dates(pd.DataFrame({"date": ["2026-12-04", config.LIVE_START_DATE]}))
    assert list(labeled["mode"]) == ["replay", "live"]


def test_nse_holidays_are_all_weekdays():
    """Every date in config.NSE_HOLIDAYS must be a valid YYYY-MM-DD weekday (Mon-Fri)."""
    from datetime import datetime

    assert len(config.NSE_HOLIDAYS) > 0
    for d_str in config.NSE_HOLIDAYS:
        dt = datetime.strptime(d_str, "%Y-%m-%d")
        assert dt.weekday() < 5, f"Holiday {d_str} falls on weekend ({dt.strftime('%A')})"
        assert is_trading_day(d_str) is False


def test_ist_date_handling_and_late_flag(isolated_live_db, monkeypatch):
    """Verify IST trading dates, 09:15 IST late cutoff, and IST timestamps on decisions."""
    from datetime import datetime, timezone
    import agent.calendar as cal
    import agent.decide as decide_mod

    test_db, dates = isolated_live_db

    # Late-night UTC (20:00 UTC) must resolve to the NEXT calendar day in IST (+05:30 = 01:30 IST)
    late_utc_as_ist = datetime(2026, 12, 8, 20, 0, 0, tzinfo=timezone.utc).astimezone(cal.IST)
    monkeypatch.setattr(cal, "now_ist", lambda: late_utc_as_ist)
    assert cal.today_ist() == "2026-12-09"

    # Boundary check at 09:15:00 IST
    assert cal.is_late_decision("2026-12-08", datetime(2026, 12, 8, 9, 15, 0, tzinfo=cal.IST)) is False
    assert cal.is_late_decision("2026-12-08", datetime(2026, 12, 8, 9, 15, 1, tzinfo=cal.IST)) is True
    assert cal.is_late_decision("2026-12-08", datetime(2026, 12, 9, 1, 0, 0, tzinfo=cal.IST)) is True

    # Add price rows for live dates >= config.LIVE_START_DATE (2026-12-07 and 2026-12-08)
    conn = db.get_conn(test_db)
    base_rows = pd.read_sql_query("SELECT * FROM prices WHERE date = ?", conn, params=(dates[-1],))
    for live_d in ("2026-12-07", "2026-12-08"):
        copy_df = base_rows.copy()
        copy_df["date"] = live_d
        copy_df.to_sql("prices", conn, if_exists="append", index=False)
    conn.close()

    # On-time live run at 09:00 IST on 2026-12-07 -> late = 0, IST created_at
    monkeypatch.setattr(decide_mod, "today_ist", lambda: "2026-12-07")
    monkeypatch.setattr(decide_mod, "now_ist", lambda: datetime(2026, 12, 7, 9, 0, 0, tzinfo=cal.IST))
    run_morning(date=None, db_path=test_db, update_data=False)
    rows_ontime = db.fetch_all(
        "SELECT date, created_at, late FROM decisions WHERE date = ?", ("2026-12-07",), db_path=test_db
    )
    assert len(rows_ontime) > 0
    assert all(r["late"] == 0 for r in rows_ontime)
    assert all(r["created_at"].endswith("+05:30") for r in rows_ontime)

    # Late live run at 09:30 IST on 2026-12-08 -> late = 1, IST created_at
    monkeypatch.setattr(decide_mod, "today_ist", lambda: "2026-12-08")
    monkeypatch.setattr(decide_mod, "now_ist", lambda: datetime(2026, 12, 8, 9, 30, 0, tzinfo=cal.IST))
    run_morning(date=None, db_path=test_db, update_data=False)
    rows_late = db.fetch_all(
        "SELECT date, created_at, late FROM decisions WHERE date = ?", ("2026-12-08",), db_path=test_db
    )
    assert len(rows_late) > 0
    assert all(r["late"] == 1 for r in rows_late)
    assert all(r["created_at"].endswith("+05:30") for r in rows_late)


def test_execute_catchup_settles_pending_days_idempotently(isolated_live_db):
    """run_evening settles pending days sequentially once bars exist, and stays idempotent."""
    from agent.execute import get_pending_decision_dates

    test_db, dates = isolated_live_db
    day1 = dates[-2]
    day2 = dates[-1]
    sym = config.NIFTY50_SYMBOLS[0]

    for d in (day1, day2):
        db.insert_row(
            "decisions",
            {
                "date": d,
                "symbol": sym,
                "action": "BUY",
                "tokens": 0.4,
                "predicted_return": 0.005,
                "rank_pct": 0.95,
                "reasoning": "catchup test",
                "model_version": "test_v1",
                "features_json": "{}",
                "reflection": "",
                "late": 0,
                "created_at": f"{d}T08:45:00+05:30",
            },
            db_path=test_db,
        )

    assert get_pending_decision_dates(day2, db_path=test_db) == [day1, day2]

    # Remove day2 prices to simulate delayed market data on day2 while day1 is ready
    conn = db.get_conn(test_db)
    saved_day2_prices = pd.read_sql_query("SELECT * FROM prices WHERE date = ?", conn, params=(day2,))
    conn.execute("DELETE FROM prices WHERE date = ?", (day2,))
    conn.commit()
    conn.close()

    run_evening(date=day2, db_path=test_db)

    daily_after_1 = db.fetch_all("SELECT date, total_value FROM portfolio_daily ORDER BY date", db_path=test_db)
    tx_after_1 = db.fetch_all("SELECT date FROM transactions ORDER BY date", db_path=test_db)
    dec1 = db.fetch_one("SELECT outcome, realized_pnl FROM decisions WHERE date = ?", (day1,), db_path=test_db)
    dec2 = db.fetch_one("SELECT outcome, realized_pnl FROM decisions WHERE date = ?", (day2,), db_path=test_db)

    assert [r["date"] for r in daily_after_1] == [day1]
    assert [r["date"] for r in tx_after_1] == [day1]
    assert dec1["outcome"] in ("WIN", "LOSS")
    assert dec1["realized_pnl"] is not None
    assert dec2["outcome"] is None
    assert dec2["realized_pnl"] is None
    assert get_pending_decision_dates(day2, db_path=test_db) == [day2]

    # Restore day2 prices and run evening catch-up again
    conn = db.get_conn(test_db)
    saved_day2_prices.to_sql("prices", conn, if_exists="append", index=False)
    conn.close()

    run_evening(date=day2, db_path=test_db)

    daily_after_2 = db.fetch_all("SELECT date, total_value FROM portfolio_daily ORDER BY date", db_path=test_db)
    tx_after_2 = db.fetch_all("SELECT date FROM transactions ORDER BY date", db_path=test_db)
    dec2_settled = db.fetch_one("SELECT outcome, realized_pnl FROM decisions WHERE date = ?", (day2,), db_path=test_db)

    assert [r["date"] for r in daily_after_2] == [day1, day2]
    assert [r["date"] for r in tx_after_2] == [day1, day2]
    assert dec2_settled["outcome"] in ("WIN", "LOSS")
    assert dec2_settled["realized_pnl"] is not None
    assert get_pending_decision_dates(day2, db_path=test_db) == []

    # Re-running must be strictly idempotent
    run_evening(date=day2, db_path=test_db)
    daily_after_3 = db.fetch_all("SELECT date, total_value FROM portfolio_daily ORDER BY date", db_path=test_db)
    tx_after_3 = db.fetch_all("SELECT date FROM transactions ORDER BY date", db_path=test_db)
    assert daily_after_3 == daily_after_2
    assert tx_after_3 == tx_after_2

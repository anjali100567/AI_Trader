import sqlite3
import pandas as pd
import pytest

import config
from dashboard.data import (
    compute_overview_metrics,
    format_outcome,
    get_read_only_conn,
    load_champion,
    load_daily_log,
    load_decisions,
    load_model_health,
    load_model_runs,
    load_portfolio_daily,
    load_transactions,
)
import db


def test_dashboard_handles_missing_db_gracefully(tmp_path):
    missing = str(tmp_path / "does_not_exist.db")
    assert get_read_only_conn(missing) is None
    assert load_portfolio_daily(missing).empty
    assert load_decisions(missing).empty
    assert load_transactions(missing).empty
    assert load_model_runs(missing).empty
    assert load_model_health(missing).empty
    assert load_daily_log(missing).empty


def test_dashboard_handles_empty_or_missing_tables(tmp_path):
    db_file = str(tmp_path / "partial.db")
    # Create DB with only an empty prices table (all other tables missing)
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE prices (date TEXT, symbol TEXT, close REAL);")
    conn.commit()
    conn.close()

    # Read-only connection should fail if someone attempts a write
    ro_conn = get_read_only_conn(db_file)
    assert ro_conn is not None
    with pytest.raises(sqlite3.OperationalError):
        ro_conn.execute("INSERT INTO prices VALUES ('2026-12-01', 'A.NS', 100.0)")
    ro_conn.close()

    # Loaders for missing tables must return empty DataFrames without crashing
    assert load_portfolio_daily(db_file).empty
    assert load_decisions(db_file).empty
    assert load_transactions(db_file).empty
    assert load_model_runs(db_file).empty
    assert load_model_health(db_file).empty
    assert load_daily_log(db_file).empty


def test_overview_metrics_and_champion_parsing(tmp_path):
    pf = pd.DataFrame(
        {
            "date": ["2026-12-01", "2026-12-02", "2026-12-03"],
            "total_value": [100000.0, 102000.0, 101000.0],
            "nifty_value": [100000.0, 100500.0, 100800.0],
        }
    )
    tx = pd.DataFrame(
        {
            "date": ["2026-12-02", "2026-12-03"],
            "pnl": [2000.0, -1000.0],
        }
    )
    dec = pd.DataFrame(
        {
            "date": ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"],
            "action": ["NO_TRADE", "BUY", "BUY", "BUY"],
            "outcome": [None, "WIN", "WIN", "LOSS"],
        }
    )
    m = compute_overview_metrics(pf, tx, dec, starting_cash=100000.0)
    assert m["total_pnl"] == 1000.0
    assert m["trades_count"] == 2
    assert m["win_rate"] == pytest.approx(2 / 3)
    assert m["days_in_cash"] == 1
    assert m["max_drawdown"] < 0

    assert format_outcome("WIN") == "WIN"
    assert format_outcome("LOSS") == "LOSS"
    assert format_outcome(None) == "—"
    assert format_outcome("") == "—"
    assert load_champion(tmp_path / "missing_champ.json") == {}


def test_dashboard_reads_outcome_columns_from_db(tmp_path):
    test_db = str(tmp_path / "dash_outcomes.db")
    db.init_db(test_db)

    dec_id = db.insert_row(
        "decisions",
        {
            "date": "2026-12-03",
            "symbol": "RELIANCE.NS",
            "action": "BUY",
            "tokens": 0.4,
            "predicted_return": 0.005,
            "rank_pct": 0.95,
            "reasoning": "pred +0.50%",
            "model_version": "xgb_v2_20261122_142911",
            "features_json": "{}",
            "reflection": "",
            "outcome": "WIN",
            "realized_pnl": 250.5,
            "realized_ret": 0.0062,
            "late": 1,
            "created_at": "2026-12-03T09:00:00",
        },
        db_path=test_db,
    )
    db.insert_row(
        "transactions",
        {
            "decision_id": dec_id,
            "date": "2026-12-03",
            "symbol": "RELIANCE.NS",
            "side": "BUY",
            "qty": 10.0,
            "entry_price": 1200.0,
            "exit_price": 1226.0,
            "fees": 9.5,
            "pnl": 250.5,
            "pnl_pct": 0.0062,
        },
        db_path=test_db,
    )

    decs = load_decisions(test_db)
    txs = load_transactions(test_db)
    assert decs.iloc[0]["outcome"] == "WIN"
    assert decs.iloc[0]["realized_pnl"] == 250.5
    assert decs.iloc[0]["realized_ret"] == 0.0062
    assert decs.iloc[0]["late"] == 1
    assert txs.iloc[0]["outcome"] == "WIN"
    assert decs.iloc[0]["realized_ret"] == 0.0062
    assert txs.iloc[0]["outcome"] == "WIN"

import pytest
import sqlite3
import db

@pytest.fixture
def temp_db(tmp_path):
    """Provides a temporary SQLite database path for isolated testing."""
    test_db_path = str(tmp_path / "test_trader.db")
    return test_db_path

def test_init_db_runs_twice_without_error(temp_db):
    # Running first time
    db.init_db(temp_db)
    # Running second time (idempotency check)
    db.init_db(temp_db)

    conn = db.get_conn(temp_db)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row["name"] for row in cur.fetchall()]
    conn.close()

    assert "prices" in tables

def test_all_six_tables_exist(temp_db):
    db.init_db(temp_db)
    expected_tables = {
        "prices",
        "decisions",
        "transactions",
        "portfolio_daily",
        "model_runs",
        "news_signals",
    }

    conn = db.get_conn(temp_db)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
    existing_tables = {row["name"] for row in cur.fetchall()}
    conn.close()

    assert expected_tables.issubset(existing_tables)

def test_insert_and_read_decisions_and_transactions(temp_db):
    db.init_db(temp_db)

    # Insert into decisions
    decision_data = {
        "date": "2026-11-21",
        "symbol": "RELIANCE.NS",
        "action": "BUY",
        "tokens": 42.0,
        "predicted_return": 0.025,
        "confidence": 0.85,
        "reasoning": "Strong breakout pattern on daily chart with volume spike.",
        "model_version": "v1.0.0",
        "features_json": '{"rsi": 62.5, "macd": 1.2}',
        "reflection": "Initial pilot signal test.",
        "created_at": "2026-11-21T22:50:00",
    }
    decision_id = db.insert_row("decisions", decision_data, db_path=temp_db)
    assert decision_id is not None
    assert decision_id > 0

    # Read back decision
    saved_decision = db.fetch_one(
        "SELECT * FROM decisions WHERE id = ?",
        (decision_id,),
        db_path=temp_db
    )
    assert saved_decision is not None
    assert saved_decision["symbol"] == "RELIANCE.NS"
    assert saved_decision["action"] == "BUY"
    assert saved_decision["confidence"] == 0.85
    assert saved_decision["features_json"] == '{"rsi": 62.5, "macd": 1.2}'

    # Insert into transactions referencing decision_id
    transaction_data = {
        "decision_id": decision_id,
        "date": "2026-11-21",
        "symbol": "RELIANCE.NS",
        "side": "BUY",
        "qty": 10.0,
        "entry_price": 2500.0,
        "exit_price": 2550.0,
        "fees": 25.0,
        "pnl": 475.0,
        "pnl_pct": 0.019,
    }
    tx_id = db.insert_row("transactions", transaction_data, db_path=temp_db)
    assert tx_id is not None
    assert tx_id > 0

    # Read back transaction
    saved_tx = db.fetch_one(
        "SELECT * FROM transactions WHERE id = ?",
        (tx_id,),
        db_path=temp_db
    )
    assert saved_tx is not None
    assert saved_tx["decision_id"] == decision_id
    assert saved_tx["symbol"] == "RELIANCE.NS"
    assert saved_tx["side"] == "BUY"
    assert saved_tx["qty"] == 10.0
    assert saved_tx["entry_price"] == 2500.0
    assert saved_tx["pnl"] == 475.0

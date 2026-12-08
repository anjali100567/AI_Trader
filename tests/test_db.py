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
        "rank_pct": 0.85,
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
    assert saved_decision["rank_pct"] == 0.85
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


def test_migrate_confidence_to_rank_pct_preserves_data(temp_db):
    """Verify safe migration from legacy decisions.confidence to decisions.rank_pct."""
    conn = db.get_conn(temp_db)
    with conn:
        conn.execute("""
            CREATE TABLE decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT,
                symbol TEXT,
                action TEXT,
                tokens REAL,
                predicted_return REAL,
                confidence REAL,
                reasoning TEXT,
                model_version TEXT,
                features_json TEXT,
                reflection TEXT,
                created_at TEXT
            );
        """)
        conn.execute(
            """
            INSERT INTO decisions (date, symbol, action, tokens, predicted_return, confidence, reasoning)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            ("2026-10-23", "INFY.NS", "BUY", 0.4, 0.015, 0.92, "Legacy row"),
        )
    conn.close()

    # Running init_db must migrate confidence -> rank_pct and keep existing data
    db.init_db(temp_db)

    conn = db.get_conn(temp_db)
    cols = [r["name"] for r in conn.execute("PRAGMA table_info(decisions)").fetchall()]
    row = conn.execute("SELECT * FROM decisions WHERE symbol = 'INFY.NS'").fetchone()
    conn.close()

    assert "rank_pct" in cols
    assert "confidence" not in cols
    assert row is not None
    assert row["rank_pct"] == 0.92
    assert row["reasoning"] == "Legacy row"


def test_migrate_reflection_outcome_columns_idempotent(temp_db):
    """
    Verify safe idempotent migration of outcome, realized_pnl, realized_ret
    from structured reflection strings into real columns, clearing reflection.
    """
    conn = db.get_conn(temp_db)
    with conn:
        conn.execute("""
            CREATE TABLE decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT,
                symbol TEXT,
                action TEXT,
                tokens REAL,
                predicted_return REAL,
                rank_pct REAL,
                reasoning TEXT,
                model_version TEXT,
                features_json TEXT,
                reflection TEXT,
                created_at TEXT
            );
        """)
        conn.executemany(
            """
            INSERT INTO decisions (date, symbol, action, tokens, predicted_return, rank_pct, reasoning, reflection)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("2026-11-03", "SHRIRAMFIN.NS", "BUY", 0.4, 0.0048, 0.96, "pred +0.48%", "outcome=WIN, realized_pnl=19.21, ret=0.05%"),
                ("2026-12-03", "TATASTEEL.NS", "BUY", 0.4, 0.0035, 0.98, "pred +0.35%", "outcome=LOSS, realized_pnl=-208.92, ret=-0.52%"),
                ("2026-12-04", "CASH", "NO_TRADE", 0.0, 0.0020, 0.0, "below threshold", ""),
                ("2026-12-05", "INFY.NS", "BUY", 0.4, 0.0050, 0.90, "manual", "GenAI note preserved"),
            ],
        )
    conn.close()

    # Run init_db twice (idempotency check)
    db.init_db(temp_db)
    db.init_db(temp_db)

    conn = db.get_conn(temp_db)
    cols = [r["name"] for r in conn.execute("PRAGMA table_info(decisions)").fetchall()]
    rows = {r["symbol"]: dict(r) for r in conn.execute("SELECT * FROM decisions").fetchall()}
    conn.close()

    assert {"outcome", "realized_pnl", "realized_ret"}.issubset(set(cols))

    win_row = rows["SHRIRAMFIN.NS"]
    assert win_row["outcome"] == "WIN"
    assert abs(win_row["realized_pnl"] - 19.21) < 1e-6
    assert abs(win_row["realized_ret"] - 0.0005) < 1e-6
    assert win_row["reflection"] == ""

    loss_row = rows["TATASTEEL.NS"]
    assert loss_row["outcome"] == "LOSS"
    assert abs(loss_row["realized_pnl"] - (-208.92)) < 1e-6
    assert abs(loss_row["realized_ret"] - (-0.0052)) < 1e-6
    assert loss_row["reflection"] == ""

    cash_row = rows["CASH"]
    assert cash_row["outcome"] is None
    assert cash_row["realized_pnl"] is None
    assert cash_row["realized_ret"] is None

    note_row = rows["INFY.NS"]
    assert note_row["outcome"] is None
    assert note_row["reflection"] == "GenAI note preserved"

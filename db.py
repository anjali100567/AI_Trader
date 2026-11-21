import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import config

def get_conn(db_path: Optional[str] = None) -> sqlite3.Connection:
    """
    Get a connection to the SQLite database.
    Enables foreign key constraints and dictionary-like row access.
    """
    path = db_path or config.DB_PATH
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.row_factory = sqlite3.Row
    return conn

def init_db(db_path: Optional[str] = None) -> None:
    """
    Initializes the database schema if tables do not already exist.
    This function is idempotent.
    """
    conn = get_conn(db_path)
    try:
        with conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS prices (
                    date TEXT,
                    symbol TEXT,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    volume REAL,
                    PRIMARY KEY (date, symbol)
                );

                CREATE TABLE IF NOT EXISTS decisions (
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

                CREATE TABLE IF NOT EXISTS transactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_id INTEGER REFERENCES decisions(id),
                    date TEXT,
                    symbol TEXT,
                    side TEXT,
                    qty REAL,
                    entry_price REAL,
                    exit_price REAL,
                    fees REAL,
                    pnl REAL,
                    pnl_pct REAL
                );

                CREATE TABLE IF NOT EXISTS portfolio_daily (
                    date TEXT PRIMARY KEY,
                    cash REAL,
                    holdings_value REAL,
                    total_value REAL,
                    nifty_value REAL
                );

                CREATE TABLE IF NOT EXISTS model_runs (
                    version TEXT PRIMARY KEY,
                    trained_on TEXT,
                    train_rows INTEGER,
                    metrics_json TEXT,
                    promoted INTEGER
                );

                CREATE TABLE IF NOT EXISTS news_signals (
                    date TEXT,
                    symbol TEXT,
                    sentiment REAL,
                    event_type TEXT,
                    impact TEXT,
                    reason TEXT
                );
            """)
    finally:
        conn.close()

def insert_row(
    table: str,
    row: Dict[str, Any],
    conn: Optional[sqlite3.Connection] = None,
    db_path: Optional[str] = None
) -> int:
    """
    Insert a dictionary row into the specified table.
    Returns the lastrowid.
    """
    columns = list(row.keys())
    placeholders = ", ".join(["?"] * len(columns))
    col_str = ", ".join(columns)
    sql = f"INSERT INTO {table} ({col_str}) VALUES ({placeholders})"
    values = tuple(row[col] for col in columns)

    should_close = False
    if conn is None:
        conn = get_conn(db_path)
        should_close = True

    try:
        with conn:
            cur = conn.cursor()
            cur.execute(sql, values)
            last_id = cur.lastrowid
            return last_id
    finally:
        if should_close:
            conn.close()

def fetch_all(
    query: str,
    params: Union[Tuple[Any, ...], List[Any]] = (),
    conn: Optional[sqlite3.Connection] = None,
    db_path: Optional[str] = None
) -> List[sqlite3.Row]:
    """
    Execute a SELECT query and return all results as Row objects.
    """
    should_close = False
    if conn is None:
        conn = get_conn(db_path)
        should_close = True

    try:
        cur = conn.cursor()
        cur.execute(query, params)
        return cur.fetchall()
    finally:
        if should_close:
            conn.close()

def fetch_one(
    query: str,
    params: Union[Tuple[Any, ...], List[Any]] = (),
    conn: Optional[sqlite3.Connection] = None,
    db_path: Optional[str] = None
) -> Optional[sqlite3.Row]:
    """
    Execute a SELECT query and return a single row or None.
    """
    should_close = False
    if conn is None:
        conn = get_conn(db_path)
        should_close = True

    try:
        cur = conn.cursor()
        cur.execute(query, params)
        return cur.fetchone()
    finally:
        if should_close:
            conn.close()

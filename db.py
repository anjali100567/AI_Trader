import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import config

_REFLECTION_OUTCOME_RE = re.compile(
    r"^\s*outcome=(WIN|LOSS)\s*,\s*realized_pnl=([-+]?\d+(?:\.\d+)?)\s*,\s*ret=([-+]?\d+(?:\.\d+)?)%\s*$"
)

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
    Initializes the database schema if tables do not already exist,
    and safely migrates existing tables if needed.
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
                    rank_pct REAL,
                    reasoning TEXT,
                    model_version TEXT,
                    features_json TEXT,
                    reflection TEXT,
                    outcome TEXT,
                    realized_pnl REAL,
                    realized_ret REAL,
                    late INTEGER DEFAULT 0,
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

                CREATE TABLE IF NOT EXISTS model_health (
                    date TEXT,
                    model_version TEXT,
                    live_ic REAL,
                    rolling_ic_20d REAL,
                    hit_rate REAL,
                    n_preds INTEGER,
                    PRIMARY KEY (date, model_version)
                );

                CREATE TABLE IF NOT EXISTS daily_log (
                    date TEXT PRIMARY KEY,
                    summary TEXT,
                    created_at TEXT
                );
            """)

            # Safe migration: if decisions table was created previously with 'confidence', rename to 'rank_pct'
            cur = conn.cursor()
            cur.execute("PRAGMA table_info(decisions);")
            columns = [col["name"] for col in cur.fetchall()]
            if "confidence" in columns and "rank_pct" not in columns:
                conn.execute("ALTER TABLE decisions RENAME COLUMN confidence TO rank_pct;")

            # Safe migration: add outcome, realized_pnl, realized_ret, late columns if missing
            if "outcome" not in columns:
                conn.execute("ALTER TABLE decisions ADD COLUMN outcome TEXT;")
            if "realized_pnl" not in columns:
                conn.execute("ALTER TABLE decisions ADD COLUMN realized_pnl REAL;")
            if "realized_ret" not in columns:
                conn.execute("ALTER TABLE decisions ADD COLUMN realized_ret REAL;")
            if "late" not in columns:
                conn.execute("ALTER TABLE decisions ADD COLUMN late INTEGER DEFAULT 0;")
                # Mark existing live decisions created after 09:15 as late
                live_rows = conn.execute(
                    "SELECT id, date, created_at FROM decisions WHERE date >= ? AND created_at IS NOT NULL",
                    (config.LIVE_START_DATE,),
                ).fetchall()
                for lr in live_rows:
                    ts = str(lr["created_at"])
                    d_str = str(lr["date"])
                    if ts[:10] > d_str or (ts[:10] == d_str and ts[11:16] > "09:15"):
                        conn.execute("UPDATE decisions SET late = 1 WHERE id = ?", (lr["id"],))

            # Migrate structured "outcome=..., realized_pnl=..., ret=..." strings from reflection
            rows = conn.execute(
                "SELECT id, reflection, outcome, realized_pnl, realized_ret FROM decisions "
                "WHERE reflection IS NOT NULL AND reflection != ''"
            ).fetchall()
            for r in rows:
                match = _REFLECTION_OUTCOME_RE.match(r["reflection"])
                if match:
                    outcome_val = match.group(1)
                    pnl_val = float(match.group(2))
                    ret_val = float(match.group(3)) / 100.0
                    conn.execute(
                        """
                        UPDATE decisions
                        SET outcome = COALESCE(outcome, ?),
                            realized_pnl = COALESCE(realized_pnl, ?),
                            realized_ret = COALESCE(realized_ret, ?),
                            reflection = ''
                        WHERE id = ?
                        """,
                        (outcome_val, pnl_val, ret_val, r["id"]),
                    )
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

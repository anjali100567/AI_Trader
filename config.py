import os
from pathlib import Path
from dotenv import load_dotenv

# Base Directory
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables from .env file
load_dotenv(dotenv_path=BASE_DIR / ".env")

# Secrets
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Benchmark & Trading Universe (Nifty 50 tickers with .NS suffix)
BENCHMARK = "^NSEI"

NIFTY50_SYMBOLS = [
    "ADANIENT.NS",
    "ADANIPORTS.NS",
    "APOLLOHOSP.NS",
    "ASIANPAINT.NS",
    "AXISBANK.NS",
    "BAJAJ-AUTO.NS",
    "BAJFINANCE.NS",
    "BAJAJFINSV.NS",
    "BEL.NS",
    "BPCL.NS",
    "BHARTIARTL.NS",
    "BRITANNIA.NS",
    "CIPLA.NS",
    "COALINDIA.NS",
    "DRREDDY.NS",
    "EICHERMOT.NS",
    "GRASIM.NS",
    "HCLTECH.NS",
    "HDFCBANK.NS",
    "HDFCLIFE.NS",
    "HEROMOTOCO.NS",
    "HINDALCO.NS",
    "HINDUNILVR.NS",
    "ICICIBANK.NS",
    "ITC.NS",
    "INDUSINDBK.NS",
    "INFY.NS",
    "JSWSTEEL.NS",
    "KOTAKBANK.NS",
    "LT.NS",
    "M&M.NS",
    "MARUTI.NS",
    "NTPC.NS",
    "NESTLEIND.NS",
    "ONGC.NS",
    "POWERGRID.NS",
    "RELIANCE.NS",
    "SBILIFE.NS",
    "SHRIRAMFIN.NS",
    "SBIN.NS",
    "SUNPHARMA.NS",
    "TCS.NS",
    "TATACONSUM.NS",
    "TATASTEEL.NS",
    "TECHM.NS",
    "TITAN.NS",
    "TRENT.NS",
    "ULTRACEMCO.NS",
    "WIPRO.NS",
]

# Paper Trading & Risk Management Parameters
LIVE_START_DATE = "2026-12-07"
STARTING_CASH = 100000  # Virtual rupees


def get_mode_label(date_str: str) -> str:
    """Return 'replay' for dates before LIVE_START_DATE, else 'live'."""
    return "replay" if date_str < LIVE_START_DATE else "live"
# Friction: 0.15% round-trip cost (split equally: 0.075% on entry, 0.075% on exit)
# fee_pct = 0.0005 (0.05%), slippage_pct = 0.00025 (0.025%) -> one-way = 0.00075
ROUND_TRIP_COST = 0.0015
FEE_PCT = 0.0005
SLIPPAGE_PCT = 0.00025

MAX_POSITION_PCT = 0.40
MAX_POSITIONS = 3

# Database Configuration
DB_PATH = str(BASE_DIR / "data" / "trader.db")

# NSE Holidays (editable list of YYYY-MM-DD dates)
NSE_HOLIDAYS = [
    # 2024
    "2024-01-22", "2024-01-26", "2024-03-08", "2024-03-25", "2024-03-29",
    "2024-04-11", "2024-04-17", "2024-05-01", "2024-05-20", "2024-06-17",
    "2024-07-17", "2024-08-15", "2024-10-02", "2024-11-01", "2024-11-15",
    "2024-12-25",
    # 2025
    "2025-01-26", "2025-02-26", "2025-03-14", "2025-03-31", "2025-04-10",
    "2025-04-14", "2025-04-18", "2025-05-01", "2025-06-07", "2025-08-15",
    "2025-08-27", "2025-10-02", "2025-10-21", "2025-10-22", "2025-11-05",
    "2025-12-25",
    # 2026
    "2026-01-26", "2026-03-03", "2026-03-20", "2026-03-30", "2026-04-03",
    "2026-04-14", "2026-05-01", "2026-05-27", "2026-06-17", "2026-08-15",
    "2026-08-28", "2026-10-02", "2026-10-20", "2026-11-10", "2026-12-25"
]

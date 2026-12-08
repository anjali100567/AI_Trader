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

# NSE Equity Segment Trading Holidays — Year: 2026
# Source: NSE Circular NSE/CMTR/71775 (Ref. 172/2025, Dec 12, 2025) &
# nseindia.com (Market Timings & Holidays), plus Maharashtra Municipal Election circular (Jan 15, 2026).
# Excludes weekend holidays (Feb 15 Mahashivratri, Mar 21 Id-Ul-Fitr, Aug 15 Independence Day, Nov 08 Diwali Laxmi Pujan).
NSE_HOLIDAYS = [
    "2026-01-15",  # Thursday — Municipal Corporation Election (Maharashtra)
    "2026-01-26",  # Monday   — Republic Day
    "2026-03-03",  # Tuesday  — Holi
    "2026-03-26",  # Thursday — Shri Ram Navami
    "2026-03-31",  # Tuesday  — Shri Mahavir Jayanti
    "2026-04-03",  # Friday   — Good Friday
    "2026-04-14",  # Tuesday  — Dr. Baba Saheb Ambedkar Jayanti
    "2026-05-01",  # Friday   — Maharashtra Day
    "2026-05-28",  # Thursday — Bakri Id
    "2026-06-26",  # Friday   — Muharram
    "2026-09-14",  # Monday   — Ganesh Chaturthi
    "2026-10-02",  # Friday   — Mahatma Gandhi Jayanti
    "2026-10-20",  # Tuesday  — Dussehra
    "2026-11-10",  # Tuesday  — Diwali-Balipratipada
    "2026-11-24",  # Tuesday  — Prakash Gurpurb Sri Guru Nanak Dev
    "2026-12-25",  # Friday   — Christmas
]

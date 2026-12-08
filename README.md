# ai-trader

An automated paper-trading system for Indian equities (Nifty 50 stocks).

## Overview
`ai-trader` simulates and executes systematic trading strategies across Nifty 50 constituent stocks with realistic friction modeling (slippage and brokerage fees), risk management limits, ML predictive modeling, and GenAI-driven market reflection and reasoning.

## Planned Architecture

```
ai-trader/
├── data/               # Persistent SQLite database (trader.db) and price caches
├── features/           # Technical indicators, statistical features, and market transforms
├── models/             # Machine learning models (XGBoost, LightGBM, Scikit-Learn)
├── agent/              # Trading logic, order allocation, risk checks, and execution
├── genai/              # LLM reasoning, reflection, and market narrative generation
├── rag/                # Contextual retrieval from financial news, disclosures, and filings
├── dashboard/          # Interactive Streamlit and Plotly analytical dashboards
├── tests/              # Automated test suite (pytest)
├── config.py           # Centralized configuration, symbols list, and parameters
├── db.py               # Lightweight SQLite storage layer (no ORM)
├── requirements.txt    # Project dependencies
└── .github/workflows/  # CI/CD and automated paper-trading actions
```

### Database Schema (SQLite)
The application uses SQLite without an ORM for transparent, portable, and low-latency access:
- **`prices`**: Historical OHLCV data per symbol and date.
- **`decisions`**: Trade recommendation logs, rank percentile (`rank_pct`), tokens, rationale, and feature snapshots.
- **`transactions`**: Executed paper trades, position changes, fees, slippage, and realized PnL.
- **`portfolio_daily`**: Daily snapshot of cash, equity holdings, total NAV, and Nifty benchmark.
- **`model_runs`**: Trained model checkpoints, metadata, metrics, and deployment status.
- **`news_signals`**: Sentiment analysis and tagged event impacts for symbols.

## Setup & Getting Started

### 1. Prerequisites
- Python 3.10+ (tested on Python 3.13)
- Git

### 2. Clone and Setup Environment
```bash
git clone <repo-url>
cd ai-trader

# Create and activate virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Variables
Create a `.env` file in the project root:
```env
GROQ_API_KEY="your-groq-api-key-here"
```

### 4. Initialize Database
You can initialize the database using Python:
```python
import db
db.init_db()
```
This generates `data/trader.db` with all tables.

### 5. Run Tests
Execute the test suite using pytest:
```bash
pytest -v
```

## Dashboard & Deploying on Streamlit Community Cloud

### Local Run
Run the read-only multipage dashboard locally from the repository root:
```bash
streamlit run dashboard/app.py
```
Then open `http://localhost:8501` in your browser.

### Deploying on Streamlit Community Cloud
1. Push your repository (including `data/trader.db`, `models/champion.json`, and `models/artifacts/*.joblib`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository and branch (`main`).
4. Set **Main file path** to `dashboard/app.py`.
5. Under **Advanced settings** (or if specifying a separate requirements file), point dependencies to `dashboard/requirements.txt` (which contains only the packages needed by the dashboard).
6. Click **Deploy**. The app opens `data/trader.db` strictly in read-only mode (`mode=ro`) with a 5-minute query cache (`ttl=300`), so scheduled GitHub Actions commits to `main` automatically refresh the dashboard within 5 minutes without write locks or conflicts.

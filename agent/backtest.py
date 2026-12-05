import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

import config
import db
from models.train import FEATURES_PARQUET_PATH, OOS_PREDICTIONS_PATH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("agent.backtest")

BACKTEST_EQUITY_PATH = Path(config.BASE_DIR) / "data" / "backtest_equity.csv"
BACKTEST_TRADES_PATH = Path(config.BASE_DIR) / "data" / "backtest_trades.csv"

def compute_metrics(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    starting_cash: float = config.STARTING_CASH,
) -> Dict[str, Any]:
    """
    Computes summary trading metrics:
    gross return, net return, CAGR, Sharpe ratio, max drawdown, win rate,
    average trade return (gross and net), number of trades, and turnover.
    """
    if equity_df.empty:
        return {
            "gross_return": 0.0,
            "net_return": 0.0,
            "total_return": 0.0,  # alias for net_return
            "cagr": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "win_rate": 0.0,
            "avg_trade_ret": 0.0,
            "avg_gross_trade_ret": 0.0,
            "avg_cost_per_trade": 0.0,
            "num_trades": 0,
            "turnover": 0.0,
        }

    final_val = equity_df["total_value"].iloc[-1]
    net_return = (final_val / starting_cash) - 1.0

    # Gross equity curve tracking if available
    if "gross_value" in equity_df.columns:
        final_gross = equity_df["gross_value"].iloc[-1]
        gross_return = (final_gross / starting_cash) - 1.0
    else:
        gross_return = net_return

    dates = pd.to_datetime(equity_df["date"])
    num_days = (dates.iloc[-1] - dates.iloc[0]).days
    if num_days > 0:
        years = num_days / 365.25
        cagr = ((final_val / starting_cash) ** (1.0 / years)) - 1.0 if final_val > 0 else -1.0
    else:
        cagr = 0.0

    daily_rets = equity_df["total_value"].pct_change().dropna()
    if len(daily_rets) > 1 and daily_rets.std() > 1e-8:
        sharpe = (daily_rets.mean() / daily_rets.std()) * np.sqrt(252)
    else:
        sharpe = 0.0

    cumulative = equity_df["total_value"]
    rolling_max = cumulative.cummax()
    drawdown = (cumulative - rolling_max) / rolling_max
    max_drawdown = float(drawdown.min())

    num_trades = len(trades_df)
    if num_trades > 0:
        win_rate = float((trades_df["pnl"] > 0).mean())
        avg_trade_ret = float(trades_df["pnl_pct"].mean())
        
        # Gross trade return = (gross_exit - entry) / entry
        if "gross_pnl_pct" in trades_df.columns:
            avg_gross_trade_ret = float(trades_df["gross_pnl_pct"].mean())
        else:
            avg_gross_trade_ret = avg_trade_ret

        # Average cost per trade in rupees or percent
        if "fees" in trades_df.columns:
            avg_cost_per_trade = float(trades_df["fees"].mean())
        else:
            avg_cost_per_trade = 0.0

        total_trade_volume = (trades_df["entry_value"] + trades_df["exit_value"]).sum()
        turnover = float(total_trade_volume / starting_cash)
    else:
        win_rate = 0.0
        avg_trade_ret = 0.0
        avg_gross_trade_ret = 0.0
        avg_cost_per_trade = 0.0
        turnover = 0.0

    return {
        "gross_return": gross_return,
        "net_return": net_return,
        "total_return": net_return,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
        "avg_trade_ret": avg_trade_ret,
        "avg_gross_trade_ret": avg_gross_trade_ret,
        "avg_cost_per_trade": avg_cost_per_trade,
        "num_trades": num_trades,
        "turnover": turnover,
    }

def run_simulation(
    predictions_df: pd.DataFrame,
    prices_df: Optional[pd.DataFrame] = None,
    pred_col: str = "pred",
    min_threshold: Optional[float] = 0.003,
    cost_aware_threshold: bool = False,
    holding_days: int = 1,
    regime_filter: bool = False,
    max_positions: int = config.MAX_POSITIONS,
    max_position_pct: float = config.MAX_POSITION_PCT,
    fee_pct: float = config.FEE_PCT,
    slippage_pct: float = config.SLIPPAGE_PCT,
    starting_cash: float = config.STARTING_CASH,
    db_path: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Simulates paper trading rules strictly on OOS predictions:
    - Daily rotation (holding_days=1) or Multi-day holding (holding_days=5).
    - In holding_days=5: buy at open D+1, hold 5 days, exit at close D+5.
      A stock cannot be bought while already held.
    - cost_aware_threshold: only trade if pred > 2 * round_trip_cost.
    - regime_filter: skip trades when VIX > trailing 1y 80th pct OR Nifty < 50d MA.
    - Calculates both net portfolio equity and gross portfolio equity (zero friction).
    """
    if prices_df is None:
        conn = db.get_conn(db_path)
        try:
            prices_df = pd.read_sql_query(
                "SELECT date, symbol, open, close FROM prices ORDER BY date ASC",
                conn,
            )
        finally:
            conn.close()

    price_lookup = prices_df.set_index(["date", "symbol"])

    # Load volatility and regime features if missing from predictions_df
    need_cols = {"realized_vol_20", "vix_above_p80", "nifty_above_ma_50"}
    missing = need_cols - set(predictions_df.columns)
    if missing and Path(FEATURES_PARQUET_PATH).exists():
        feat = pd.read_parquet(FEATURES_PARQUET_PATH)
        predictions_df = predictions_df.merge(
            feat[["date", "symbol"] + list(missing)],
            on=["date", "symbol"],
            how="left",
        )

    # Fill defaults if any remain missing
    if "realized_vol_20" not in predictions_df.columns:
        predictions_df["realized_vol_20"] = 0.20
    if "vix_above_p80" not in predictions_df.columns:
        predictions_df["vix_above_p80"] = 0.0
    if "nifty_above_ma_50" not in predictions_df.columns:
        predictions_df["nifty_above_ma_50"] = 1.0

    vol = predictions_df["realized_vol_20"].fillna(0.20).clip(lower=0.05)
    predictions_df["score"] = predictions_df[pred_col] / vol

    all_price_dates = sorted(prices_df["date"].unique())
    date_to_idx = {d: i for i, d in enumerate(all_price_dates)}
    unique_dates = sorted(predictions_df["date"].unique())

    # Round trip cost calculation
    round_trip_cost = 2.0 * (fee_pct + slippage_pct)
    threshold = (2.0 * round_trip_cost) if cost_aware_threshold else (min_threshold if min_threshold is not None else 0.0)

    cash = starting_cash
    gross_cash = starting_cash
    active_positions: List[Dict[str, Any]] = []  # for holding_days > 1
    equity_records = []
    trade_records = []

    for d_idx, date_d in enumerate(unique_dates):
        if date_d not in date_to_idx:
            continue
        p_idx = date_to_idx[date_d]
        if p_idx + 1 >= len(all_price_dates):
            continue
        date_exec = all_price_dates[p_idx + 1]

        # 1. For multi-day holding: check any existing active positions exiting today
        still_active = []
        for pos in active_positions:
            if pos["exit_date"] == date_exec:
                # Exit today at close
                sym = pos["symbol"]
                if (date_exec, sym) in price_lookup.index:
                    raw_exit = price_lookup.loc[(date_exec, sym)]["close"]
                else:
                    raw_exit = pos["entry_raw_price"]

                exit_price = raw_exit * (1.0 - slippage_pct)
                exit_val = pos["qty"] * exit_price
                exit_fee = exit_val * fee_pct
                total_fees = pos["entry_fee"] + exit_fee
                trade_pnl = exit_val - pos["entry_value"] - total_fees
                trade_pnl_pct = trade_pnl / pos["entry_value"] if pos["entry_value"] > 0 else 0.0

                gross_exit_val = pos["qty"] * raw_exit
                gross_trade_pnl = gross_exit_val - pos["gross_entry_val"]
                gross_trade_pnl_pct = gross_trade_pnl / pos["gross_entry_val"] if pos["gross_entry_val"] > 0 else 0.0

                cash += exit_val - exit_fee
                gross_cash += gross_exit_val

                trade_records.append(
                    {
                        "signal_date": pos["signal_date"],
                        "entry_date": pos["entry_date"],
                        "exit_date": date_exec,
                        "symbol": sym,
                        "side": "BUY",
                        "qty": pos["qty"],
                        "raw_open": pos["entry_raw_price"],
                        "raw_close": raw_exit,
                        "entry_price": pos["entry_price"],
                        "exit_price": exit_price,
                        "entry_value": pos["entry_value"],
                        "exit_value": exit_val,
                        "fees": total_fees,
                        "pnl": trade_pnl,
                        "pnl_pct": trade_pnl_pct,
                        "gross_pnl": gross_trade_pnl,
                        "gross_pnl_pct": gross_trade_pnl_pct,
                        "pred": pos["pred"],
                    }
                )
            else:
                still_active.append(pos)
        active_positions = still_active

        # 2. Regime filter: check conditions on signal date D
        day_preds = predictions_df[predictions_df["date"] == date_d].copy()
        regime_pass = True
        if regime_filter and not day_preds.empty:
            vix_bad = (day_preds["vix_above_p80"].iloc[0] == 1.0)
            nifty_bad = (day_preds["nifty_above_ma_50"].iloc[0] == 0.0)
            if vix_bad or nifty_bad:
                regime_pass = False

        # Available slots
        held_symbols = {p["symbol"] for p in active_positions}
        available_slots = max_positions - len(held_symbols)

        # 3. Select new positions if regime allows and slots available
        if regime_pass and available_slots > 0:
            qualifying = day_preds[
                (day_preds[pred_col] > threshold) & (~day_preds["symbol"].isin(held_symbols))
            ].copy()

            if not qualifying.empty:
                qualifying = qualifying.sort_values(by="score", ascending=False)
                selected = qualifying.head(available_slots)
            else:
                selected = pd.DataFrame()
        else:
            selected = pd.DataFrame()

        num_selected = len(selected)

        # Calculate current total equity to determine position sizes
        # Mark to market active positions
        current_holdings_val = 0.0
        current_gross_holdings = 0.0
        for pos in active_positions:
            sym = pos["symbol"]
            curr_price = price_lookup.loc[(date_exec, sym)]["close"] if (date_exec, sym) in price_lookup.index else pos["entry_price"]
            current_holdings_val += pos["qty"] * curr_price
            current_gross_holdings += pos["qty"] * curr_price

        total_portfolio_val = cash + current_holdings_val
        total_gross_val = gross_cash + current_gross_holdings

        if num_selected > 0:
            weight_per_pos = min(1.0 / max_positions, max_position_pct)
            capital_per_pos = min(total_portfolio_val * weight_per_pos, cash / num_selected)

            for _, row in selected.iterrows():
                sym = row["symbol"]
                pred_val = row[pred_col]

                if (date_exec, sym) not in price_lookup.index:
                    continue

                exec_price_row = price_lookup.loc[(date_exec, sym)]
                raw_open = exec_price_row["open"]
                raw_close = exec_price_row["close"]

                if np.isnan(raw_open) or np.isnan(raw_close) or raw_open <= 0 or raw_close <= 0:
                    continue

                entry_price = raw_open * (1.0 + slippage_pct)
                qty = capital_per_pos / entry_price
                entry_val = qty * entry_price
                entry_fee = entry_val * fee_pct

                gross_entry_val = qty * raw_open

                if holding_days == 1:
                    # Daily rotation: exit same day at close
                    exit_price = raw_close * (1.0 - slippage_pct)
                    exit_val = qty * exit_price
                    exit_fee = exit_val * fee_pct
                    total_fees = entry_fee + exit_fee

                    trade_pnl = exit_val - entry_val - total_fees
                    trade_pnl_pct = trade_pnl / entry_val if entry_val > 0 else 0.0

                    gross_exit_val = qty * raw_close
                    gross_trade_pnl = gross_exit_val - gross_entry_val
                    gross_trade_pnl_pct = gross_trade_pnl / gross_entry_val if gross_entry_val > 0 else 0.0

                    cash += trade_pnl
                    gross_cash += gross_trade_pnl

                    trade_records.append(
                        {
                            "signal_date": date_d,
                            "entry_date": date_exec,
                            "exit_date": date_exec,
                            "symbol": sym,
                            "side": "BUY",
                            "qty": qty,
                            "raw_open": raw_open,
                            "raw_close": raw_close,
                            "entry_price": entry_price,
                            "exit_price": exit_price,
                            "entry_value": entry_val,
                            "exit_value": exit_val,
                            "fees": total_fees,
                            "pnl": trade_pnl,
                            "pnl_pct": trade_pnl_pct,
                            "gross_pnl": gross_trade_pnl,
                            "gross_pnl_pct": gross_trade_pnl_pct,
                            "pred": pred_val,
                        }
                    )
                else:
                    # Multi-day holding: record position entry and schedule exit date D+holding_days
                    cash -= (entry_val + entry_fee)
                    gross_cash -= gross_entry_val

                    exec_idx = date_to_idx[date_exec]
                    exit_idx = min(exec_idx + holding_days - 1, len(all_price_dates) - 1)
                    exit_date_sched = all_price_dates[exit_idx]

                    active_positions.append(
                        {
                            "symbol": sym,
                            "signal_date": date_d,
                            "entry_date": date_exec,
                            "exit_date": exit_date_sched,
                            "qty": qty,
                            "entry_raw_price": raw_open,
                            "entry_price": entry_price,
                            "entry_value": entry_val,
                            "entry_fee": entry_fee,
                            "gross_entry_val": gross_entry_val,
                            "pred": pred_val,
                        }
                    )

        # Mark to market at end of day date_exec
        end_holdings_val = 0.0
        end_gross_holdings = 0.0
        for pos in active_positions:
            sym = pos["symbol"]
            curr_c = price_lookup.loc[(date_exec, sym)]["close"] if (date_exec, sym) in price_lookup.index else pos["entry_price"]
            end_holdings_val += pos["qty"] * curr_c
            end_gross_holdings += pos["qty"] * curr_c

        daily_total = cash + end_holdings_val
        daily_gross = gross_cash + end_gross_holdings

        equity_records.append(
            {
                "date": date_exec,
                "cash": cash,
                "holdings_value": end_holdings_val,
                "total_value": daily_total,
                "gross_value": daily_gross,
            }
        )

    equity_df = pd.DataFrame(equity_records)
    trades_df = pd.DataFrame(trade_records)

    metrics = compute_metrics(equity_df, trades_df, starting_cash=starting_cash)
    return equity_df, trades_df, metrics

def run_nifty_benchmark(
    start_date: str,
    end_date: str,
    starting_cash: float = config.STARTING_CASH,
    db_path: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Computes buy-and-hold benchmark curve and metrics for Nifty 50 (^NSEI).
    """
    conn = db.get_conn(db_path)
    try:
        query = """
            SELECT date, close FROM prices
            WHERE symbol = ? AND date >= ? AND date <= ?
            ORDER BY date ASC
        """
        nifty = pd.read_sql_query(query, conn, params=(config.BENCHMARK, start_date, end_date))
    finally:
        conn.close()

    if nifty.empty:
        return pd.DataFrame(), {}

    first_close = nifty["close"].iloc[0]
    nifty["total_value"] = starting_cash * (nifty["close"] / first_close)
    nifty["cash"] = 0.0
    nifty["holdings_value"] = nifty["total_value"]
    nifty["gross_value"] = nifty["total_value"]

    metrics = compute_metrics(nifty, pd.DataFrame(), starting_cash=starting_cash)
    return nifty, metrics

def evaluate_cost_scenarios(
    predictions_df: pd.DataFrame,
    cost_scenarios: List[float] = [0.0030, 0.0015, 0.0010, 0.0005],
    pred_col: str = "pred",
) -> pd.DataFrame:
    """
    Evaluates net returns under different round-trip friction levels (e.g. 0.30%, 0.15%, 0.10%, 0.05%).
    Fee and slippage are split equally between entry and exit.
    """
    rows = []
    for rt in cost_scenarios:
        # fee = rt / 4, slippage = rt / 4 (so each entry is rt/2 and exit is rt/2)
        one_way_half = rt / 4.0
        _, _, m = run_simulation(
            predictions_df=predictions_df,
            pred_col=pred_col,
            fee_pct=one_way_half,
            slippage_pct=one_way_half,
        )
        rows.append(
            {
                "Round-Trip Cost": f"{rt:.2%}",
                "Gross Return": f"{m['gross_return']:.2%}",
                "Net Return": f"{m['net_return']:.2%}",
                "Sharpe": f"{m['sharpe']:.2f}",
                "Trades": m["num_trades"],
                "Win Rate": f"{m['win_rate']:.2%}",
            }
        )
    return pd.DataFrame(rows)

if __name__ == "__main__":
    from models.baselines import generate_baseline_predictions

    print("=== AI-Trader Diagnostics & Comparative Backtest ===")
    aligned_df = generate_baseline_predictions()

    # Cost scenario table for v1
    print("\n--- Cost Scenarios for v1 (Round-trip Friction) ---")
    cost_table = evaluate_cost_scenarios(aligned_df, pred_col="pred_model")
    print(cost_table.to_string(index=False))

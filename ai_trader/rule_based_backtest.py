"""
Rule‑based backtesting script for AI Trader.

This module provides a command‑line interface to run a rule‑based backtest,
for example using the Fibonacci scalping strategy defined in
``ai_trader/strategies/fibonacci_scalping.py``.  The backtest produces a
``history.csv`` (per‑bar results) and ``metrics.json`` (summary statistics) in
a new run directory under ``results/``.  These files are compatible with the
Streamlit dashboard, so you can inspect the equity curve, positions, and
performance metrics alongside RL backtests.

Usage:

    python ai_trader/rule_based_backtest.py --config configs/btcusdt_1m_scalping.yaml

The script assumes that the configuration file specifies a CSV path for 1‑minute
OHLCV data in ``data.save_csv``.  You should download or prepare this file
before running the backtest.
"""

import argparse
import json
import os
from typing import Dict

import numpy as np
import pandas as pd

from ai_trader.utils.config import Config
from ai_trader.utils.logger import get_logger

# Import the new Fibonacci confluence strategy.  If this file is being added to
# an existing project, ensure that `fibonacci_confluence_scalping.py` resides
# either in this directory or on the Python path.  We fall back to the old
# strategy if the new one is not available.
try:
    from fibonacci_confluence_scalping import (
        fibonacci_confluence_scalping_strategy,
    )  # type: ignore  # noqa: F401
except ImportError:
    fibonacci_confluence_scalping_strategy = None  # type: ignore
    from ai_trader.strategies.fibonacci_scalping import (
        fibonacci_scalping_backtest,
    )

log = get_logger("rule_backtest")


def _metrics_from_equity(eq: pd.Series) -> Dict[str, float]:
    """
    Compute standard performance metrics from an equity curve.

    Parameters
    ----------
    eq : pandas.Series
        Equity time series, indexed by datetime.

    Returns
    -------
    Dict[str, float]
        Dictionary containing cumulative return, annualized return, annualized
        volatility, Sharpe ratio, maximum drawdown, Calmar ratio, and bars per year
        estimate.
    """
    if eq.empty or eq.shape[0] < 2:
        return {}
    eq = eq.dropna()
    ret = eq.pct_change().fillna(0.0)
    cumret = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    peak = eq.cummax()
    dd = (peak - eq) / (peak + 1e-12)
    mdd = float(dd.max())
    if len(eq.index) > 1:
        dt_min = (eq.index[1] - eq.index[0]).total_seconds() / 60.0
    else:
        dt_min = 60.0
    bars_per_year = int((60 / dt_min) * 24 * 365)
    ann_ret = float((1 + ret.mean()) ** bars_per_year - 1)
    ann_vol = float(ret.std() * np.sqrt(bars_per_year))
    sharpe = float(ann_ret / (ann_vol + 1e-12))
    calmar = float(ann_ret / (mdd + 1e-12))
    return {
        "cum_return": cumret,
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "calmar": calmar,
        "bars_per_year_est": bars_per_year,
    }


def run_rule_backtest(cfg: Config, df: pd.DataFrame, results_dir: str) -> None:
    """
    Run a rule‑based backtest on the given DataFrame and save results.

    Parameters
    ----------
    cfg : Config
        Configuration object loaded from a YAML config file.
    df : pandas.DataFrame
        Full dataset with datetime index, containing at least 'open','high','low','close'.
    results_dir : str
        Directory path where history.csv and metrics.json will be saved.
    """
    # Determine strategy parameters from config
    lookback = cfg.get("env", "window")
    fee_fraction = float(cfg.get("env", "fee"))
    fee_bps = fee_fraction * 10000.0  # convert fee fraction to bps
    # default MA and indicator parameters
    ma_fast = cfg.get("strategy", "ma_fast", fallback=20)
    ma_slow = cfg.get("strategy", "ma_slow", fallback=50)
    rsi_buy = cfg.get("strategy", "rsi_buy", fallback=40.0)
    rsi_sell = cfg.get("strategy", "rsi_sell", fallback=60.0)
    extension_ratio = cfg.get("strategy", "extension_ratio", fallback=1.618)
    stop_mult = cfg.get("strategy", "stop_mult", fallback=1.5)

    if fibonacci_confluence_scalping_strategy is not None:
        # Use the enhanced confluence strategy
        result = fibonacci_confluence_scalping_strategy(
            df,
            lookback=lookback,
            ma_fast=ma_fast,
            ma_slow=ma_slow,
            fee_bps=fee_bps,
            rsi_buy=rsi_buy,
            rsi_sell=rsi_sell,
            extension_ratio=extension_ratio,
            stop_mult=stop_mult,
        )
        hist = result["history"]
        metrics = result["metrics"]
    else:
        # Fall back to the simpler Fibonacci scalping backtest if the new strategy
        # is unavailable (e.g., not installed in the environment).
        ma_fast_win = 5
        ma_slow_win = 20
        hist = fibonacci_scalping_backtest(
            df,
            lookback=lookback,
            ma_fast_win=ma_fast_win,
            ma_slow_win=ma_slow_win,
            fee_bps=fee_bps,
        )
        # compute metrics from equity column
        if not hist.empty and "equity" in hist.columns:
            eq = hist["equity"]
            metrics = _metrics_from_equity(eq)
        else:
            metrics = {}
    # Save history and metrics
    os.makedirs(results_dir, exist_ok=True)
    hist.to_csv(os.path.join(results_dir, "history.csv"), index=False)
    with open(os.path.join(results_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    log.info(f"Rule‑based backtest metrics: {metrics}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a rule‑based backtest for AI Trader")
    ap.add_argument(
        "--config",
        default="configs/btcusdt_1m_scalping.yaml",
        help="Path to YAML configuration file.",
    )
    args = ap.parse_args()

    cfg = Config.load(args.config)
    csv_path = cfg.get("data", "save_csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Data CSV '{csv_path}' not found. Please download 1‑minute OHLCV data "
            f"and specify the correct path in the config."
        )
    df = pd.read_csv(csv_path)
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        df = df.set_index("datetime").sort_index()
    else:
        raise ValueError("CSV must contain a 'datetime' column in UTC.")

    # Slice dataset according to backtest window
    start = pd.Timestamp(cfg.get("backtest", "start"), tz="UTC")
    end = pd.Timestamp(cfg.get("backtest", "end"), tz="UTC")
    df_bt = df.loc[start:end].copy()
    if df_bt.empty:
        raise ValueError("No data in the specified backtest window.")

    run_id = pd.Timestamp.utcnow().strftime("run-%Y%m%d-%H%M%S")
    results_dir = os.path.join("results", run_id)
    os.makedirs(results_dir, exist_ok=True)
    # Save config snapshot
    with open(
        os.path.join(results_dir, "config_snapshot.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(cfg.raw, f, indent=2, ensure_ascii=False)
    # Run the backtest
    run_rule_backtest(cfg, df_bt, results_dir)
    log.info(f"Finished rule‑based backtest. Results saved in {results_dir}")


if __name__ == "__main__":
    main()

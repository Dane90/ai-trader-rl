import argparse, os, json
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from stable_baselines3 import PPO

from ai_trader.envs.trading_env import TradingEnv
from ai_trader.utils.config import Config
from ai_trader.utils.logger import get_logger

log = get_logger("backtest")

def _metrics_from_equity(eq: pd.Series):
    if eq.empty or eq.shape[0] < 2:
        return {}
    ret = eq.pct_change().fillna(0.0)
    cumret = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    peak = eq.cummax()
    dd = (peak - eq) / (peak + 1e-12)
    mdd = float(dd.max())
    if len(eq.index) > 1:
        dt_min = (eq.index[1] - eq.index[0]).total_seconds() / 60.0
    else:
        dt_min = 60.0
    bars_per_year = int((60/dt_min) * 24 * 365)
    ann_ret = float((1 + ret.mean())**bars_per_year - 1)
    ann_vol = float(ret.std() * np.sqrt(bars_per_year))
    sharpe = float(ann_ret / (ann_vol + 1e-12))
    calmar = float(ann_ret / (mdd + 1e-12))
    return {
        "cum_return": cumret, "ann_return": ann_ret, "ann_vol": ann_vol,
        "sharpe": sharpe, "max_drawdown": mdd, "calmar": calmar,
        "bars_per_year_est": bars_per_year
    }

def _save_plots(eq: pd.Series, results_dir: str):
    fig_dir = os.path.join(results_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    plt.figure(figsize=(10,4))
    eq.plot(); plt.title("Equity Curve"); plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "equity.png")); plt.close()
    peak = eq.cummax(); dd = (peak - eq) / (peak + 1e-12)
    plt.figure(figsize=(10,3))
    dd.plot(); plt.title("Drawdown"); plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "drawdown.png")); plt.close()

def run_backtest_to_results(cfg: Config, df: pd.DataFrame, results_dir: str, model_path: str):
    env = TradingEnv(
        df=df,
        window=cfg.get("env","window"),
        fee=cfg.get("env","fee"),
        slip_mult=cfg.get("env","slip_mult"),
        risk_c=cfg.get("env","risk_c"),
        funding_c=cfg.get("env","funding_c"),
        max_dd_stop=cfg.get("env","max_drawdown_stop"),
        alpha_compliance=cfg.get("reward","alpha_compliance"),
        beta_violation=cfg.get("reward","beta_violation"),
        vcp_gain=cfg.get("reward","vcp_gain"),
        use_long_only=cfg.get("reward","use_long_only", default=False)
    )
    model = PPO.load(model_path)

    obs, _ = env.reset()
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, done, _, info = env.step(action)
        if done: break

    os.makedirs(results_dir, exist_ok=True)
    hist = env.get_history_df()
    hist.to_csv(os.path.join(results_dir, "history.csv"))

    if not hist.empty and "equity" in hist.columns:
        eq = hist["equity"]
        _save_plots(eq, results_dir)
        metrics = _metrics_from_equity(eq)
        with open(os.path.join(results_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        log.info(f"Backtest metrics: {metrics}")
    else:
        log.warning("history.csv is empty or missing 'equity' column.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/btcusdt_1h_minervini.yaml")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    df = pd.read_csv(cfg.get("data","save_csv"))
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.set_index("datetime").sort_index()

    start = pd.Timestamp(cfg.get("backtest","start"), tz="UTC")
    end   = pd.Timestamp(cfg.get("backtest","end"), tz="UTC")
    dft = df.loc[start:end].copy()

    run_id = pd.Timestamp.utcnow().strftime("run-%Y%m%d-%H%M%S")
    results_dir = os.path.join("results", run_id)
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "config_snapshot.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.raw, f, indent=2, ensure_ascii=False)

    model_path = f'{cfg.get("train","model_dir")}/{cfg.get("train","model_name")}.zip'
    run_backtest_to_results(cfg, dft, results_dir, model_path)

if __name__ == "__main__":
    main()

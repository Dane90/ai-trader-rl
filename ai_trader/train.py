import argparse
import pandas as pd
import time
import json
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from ai_trader.utils.config import Config
from ai_trader.utils.logger import get_logger
from ai_trader.utils.train_logger import TrainLoggerCallback
from ai_trader.envs.trading_env import TradingEnv
from ai_trader.backtest import run_backtest_to_results

log = get_logger("train")


def load_data(csv_path: str):
    df = pd.read_csv(csv_path)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.set_index("datetime").sort_index()
    return df


def make_env(df, cfg, run_id):
    return TradingEnv(
        df=df,
        window=cfg.get("env", "window"),
        fee=cfg.get("env", "fee"),
        slip_mult=cfg.get("env", "slip_mult"),
        risk_c=cfg.get("env", "risk_c"),
        funding_c=cfg.get("env", "funding_c"),
        max_dd_stop=cfg.get("env", "max_drawdown_stop"),
        alpha_compliance=cfg.get("reward", "alpha_compliance"),
        beta_violation=cfg.get("reward", "beta_violation"),
        vcp_gain=cfg.get("reward", "vcp_gain"),
        use_long_only=cfg.get("reward", "use_long_only", default=False),
        run_id=run_id,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/btcusdt_1h_minervini.yaml")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    df = load_data(cfg.get("data", "save_csv"))

    # train/val split
    split = int(len(df) * 0.8)
    df_train, df_val = df.iloc[:split], df.iloc[split:]

    # results dir + snapshot
    run_id = time.strftime("run-%Y%m%d-%H%M%S")
    results_dir = os.path.join("results", run_id)
    os.makedirs(results_dir, exist_ok=True)
    with open(
        os.path.join(results_dir, "config_snapshot.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(cfg.raw, f, indent=2, ensure_ascii=False)
    log.info(f"Results dir: {results_dir}")

    env = DummyVecEnv([lambda: make_env(df_train, cfg, run_id)])
    env = VecMonitor(env)  # ✅ 에피소드 리워드/길이 로깅 활성화
    model = PPO(
        "MlpPolicy",
        env,
        batch_size=cfg.get("train", "batch_size"),
        n_steps=cfg.get("train", "n_steps"),
        gamma=cfg.get("train", "gamma"),
        gae_lambda=cfg.get("train", "gae_lambda"),
        learning_rate=cfg.get("train", "learning_rate"),
        seed=cfg.get("train", "seed"),
        verbose=1,
        # tensorboard_log=os.path.join(results_dir, "tb")  # TensorBoard 쓰려면 이 줄 활성 + pip install tensorboard
    )

    callback = TrainLoggerCallback(
        results_dir,
        checkpoint_every=200_000,
        log_every=2_000,
        rotate_every_rows=200_000,
    )

    total_ts = cfg.get("train", "total_timesteps")
    log.info(f"Start training for {total_ts:,} timesteps")
    model.learn(total_timesteps=total_ts, callback=callback)

    out_dir = cfg.get("train", "model_dir")
    out_name = cfg.get("train", "model_name")
    os.makedirs(out_dir, exist_ok=True)
    model_path = f"{out_dir}/{out_name}.zip"
    model.save(model_path)
    log.info(f"Saved model to {model_path}")

    # quick validation backtest
    run_backtest_to_results(cfg, df_val, results_dir, model_path)
    log.info("Training + quick validation backtest finished.")


if __name__ == "__main__":
    main()

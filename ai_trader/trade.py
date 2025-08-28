import argparse, time, os
import pandas as pd
from stable_baselines3 import PPO

from ai_trader.data.binance import make_exchange
from ai_trader.utils.config import Config
from ai_trader.utils.logger import get_logger
from ai_trader.envs.trading_env import TradingEnv

log = get_logger("trade")


def fetch_recent_df(ex, symbol, timeframe, limit=1200, use_futures=True):
    ohlcv = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "volume"])
    df["datetime"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.set_index("datetime").drop(columns=["ts"])
    if use_futures and hasattr(ex, "fetch_funding_rate_history"):
        fr = ex.fetch_funding_rate_history(symbol, limit=limit)
        fdf = pd.DataFrame(fr)
        fdf["datetime"] = pd.to_datetime(fdf["timestamp"], unit="ms", utc=True)
        fdf = fdf.set_index("datetime")[["fundingRate"]].rename(
            columns={"fundingRate": "funding"}
        )
        df = df.join(fdf, how="left")
    return df


def place_order_ccxt(ex, symbol, side, amount, use_futures=True):
    if use_futures:
        return ex.create_order(
            symbol,
            type="market",
            side=side,
            amount=amount,
            params={"reduceOnly": False},
        )
    else:
        return ex.create_order(symbol, type="market", side=side, amount=amount)


def _append_trade_log(symbol: str, px: float, prev_pos: int, new_pos: int, mode: str):
    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", "live_trades.csv")
    import csv

    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["datetime", "symbol", "px", "pos_prev", "pos_now", "mode"])
        w.writerow(
            [pd.Timestamp.utcnow().isoformat(), symbol, px, prev_pos, new_pos, mode]
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/btcusdt_1h_minervini.yaml")
    args = ap.parse_args()
    cfg = Config.load(args.config)

    symbol = cfg.get("symbol")
    tf = cfg.get("timeframe")
    poll_sec = cfg.get("trade", "poll_sec")
    paper = cfg.get("trade", "mode") != "live"
    order_size_usdt = cfg.get("trade", "order_size_usdt")

    ex = make_exchange(use_futures=cfg.get("data", "use_futures"))
    model = PPO.load(
        f'{cfg.get("train","model_dir")}/{cfg.get("train","model_name")}.zip'
    )

    position = 0
    log.info(f"Start {'PAPER' if paper else 'LIVE'} trading on {symbol} {tf}")

    while True:
        df = fetch_recent_df(
            ex, symbol, tf, limit=1200, use_futures=cfg.get("data", "use_futures")
        )
        env = TradingEnv(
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
        )
        obs, _ = env.reset()
        for _ in range(len(df) - env.idx - 1):
            action, _ = model.predict(obs, deterministic=True)
            obs, r, done, _, info = env.step(action)
            if done:
                break

        target_pos = env.pos
        if target_pos != position:
            px = float(df["close"].iloc[-1])
            amt = max(order_size_usdt / px, 0.0001)
            if not paper:
                if target_pos == 1 and position <= 0:
                    place_order_ccxt(
                        ex,
                        symbol,
                        "buy",
                        amt,
                        use_futures=cfg.get("data", "use_futures"),
                    )
                elif target_pos == -1 and position >= 0:
                    place_order_ccxt(
                        ex,
                        symbol,
                        "sell",
                        amt,
                        use_futures=cfg.get("data", "use_futures"),
                    )
                elif target_pos == 0:
                    side = "sell" if position == 1 else "buy"
                    place_order_ccxt(
                        ex,
                        symbol,
                        side,
                        amt,
                        use_futures=cfg.get("data", "use_futures"),
                    )
                log.info(f"EXEC live: pos {position} -> {target_pos} @ {px}")
            else:
                log.info(f"PAPER exec: pos {position} -> {target_pos} @ {px}")
            _append_trade_log(
                symbol, px, position, target_pos, "paper" if paper else "live"
            )
            position = target_pos

        time.sleep(poll_sec)


if __name__ == "__main__":
    main()

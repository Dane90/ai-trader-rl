import argparse, time
import pandas as pd
from datetime import datetime
from .binance import make_exchange

def fetch_ohlcv(ex, symbol, timeframe, since=None, limit=1500):
    all_rows = []
    since_ms = ex.parse8601(since) if since else None
    while True:
        rows = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=limit)
        if not rows:
            break
        all_rows += rows
        since_ms = rows[-1][0] + 1
        if len(rows) < limit:
            break
        time.sleep(ex.rateLimit / 1000.0)
    df = pd.DataFrame(all_rows, columns=["timestamp","open","high","low","close","volume"])
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("datetime").drop(columns=["timestamp"])
    return df

def fetch_funding_rate(ex, symbol, since=None, limit=1000):
    if not hasattr(ex, "fetch_funding_rate_history"):
        return None
    since_ms = ex.parse8601(since) if since else None
    hist = ex.fetch_funding_rate_history(symbol, since=since_ms, limit=limit)
    if not hist:
        return None
    df = pd.DataFrame(hist)
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("datetime")[["fundingRate"]].rename(columns={"fundingRate":"funding"})
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTC/USDT")
    ap.add_argument("--tf", default="1h")
    ap.add_argument("--since", default="2024-01-01T00:00:00Z")
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--save_csv", default="data/btcusdt_1h.csv")
    ap.add_argument("--use_futures", action="store_true")
    ap.add_argument("--fetch_funding", action="store_true")
    args = ap.parse_args()

    ex = make_exchange(use_futures=args.use_futures)
    ohlcv = fetch_ohlcv(ex, args.symbol, args.tf, args.since, args.limit)
    if args.fetch_funding:\
    
        fr = fetch_funding_rate(ex, args.symbol, args.since)
        if fr is not None:
            ohlcv = ohlcv.join(fr, how="left")

    ohlcv.to_csv(args.save_csv)
    print(f"Saved {len(ohlcv)} rows to {args.save_csv}")

if __name__ == "__main__":
    main()

import pandas as pd
import numpy as np

def sma(s, n): return s.rolling(n).mean()
def ema(s, n): return s.ewm(span=n, adjust=False).mean()
def rsi(close, n=14):
    delta = close.diff()
    up = delta.clip(lower=0).rolling(n).mean()
    down = (-delta.clip(upper=0)).rolling(n).mean()
    rs = up / (down + 1e-12)
    return 100 - (100 / (1 + rs))

def atr(df, n=14):
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([
        (h - l),
        (h - c.shift()).abs(),
        (l - c.shift()).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def realized_vol(close, n=30):
    return close.pct_change().rolling(n).std()

def volume_z(v, n=50):
    mu = v.rolling(n).mean()
    sd = v.rolling(n).std()
    return (v - mu) / (sd + 1e-12)

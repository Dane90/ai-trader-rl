import pandas as pd
import numpy as np
from ..features.indicators import sma, atr, realized_vol

def trend_template(df):
    """
    Minervini Trend Template(요지):
    - price > SMA50 > SMA150 > SMA200
    - SMA200 상승 기울기(>0)
    - price > SMA200, price >= 52주고점의 일정 비율
    - SMA50 > SMA150
    """
    c = df["close"]
    sma50 = sma(c, 50); sma150 = sma(c, 150); sma200 = sma(c, 200)
    cond = (
        (c > sma50) & (sma50 > sma150) & (sma150 > sma200) &
        (c > sma200) &
        (sma200 - sma200.shift(5) > 0)  # 5기간 상승 추정
    )
    # 고점 인접도: 최근 200봉 고점 대비
    highN = c.rolling(200).max()
    near_high = (c / (highN + 1e-12)).clip(0, 1)
    # 0~1 점수화
    score = 0.6*cond.astype(float) + 0.4*near_high.fillna(0)
    return score.fillna(0).rename("tt_score")

def vcp_score(df, win=40):
    """ Volatility Contraction Pattern 근사:
        - 최근 변동성(고저폭/가격) 감소 추세면 점수↑
    """
    rng = (df["high"] - df["low"]) / (df["close"] + 1e-12)
    vol = rng.rolling(10).mean()
    # 최근 win 구간에서 선형회귀 기울기(부호 반전해서 감소면 +)
    slope = vol.rolling(win).apply(lambda x: np.polyfit(np.arange(len(x)), x, 1)[0] if x.notna().all() else np.nan)
    sc = (-slope).clip(lower=0)
    sc = sc / (sc.rolling(win).max() + 1e-12)
    return sc.fillna(0).rename("vcp_score")

def rs_percentile(df, window=200):
    """ 단일 심볼 기준 RS 근사: 고점 인접도 백분위 """
    c = df["close"]
    highN = c.rolling(window).max()
    base = (c / (highN + 1e-12)).clip(0, 1)
    return base.fillna(0).rename("rs_pct")

def minervini_compliance(df, rs_window=200, vcp_win=40):
    tt = trend_template(df)
    vcp = vcp_score(df, vcp_win)
    rs  = rs_percentile(df, rs_window)
    # 종합 0~1
    comp = (0.5*tt + 0.3*rs + 0.2*vcp).clip(0, 1)
    out = pd.concat([tt, vcp, rs, comp.rename("mnv_comp")], axis=1)
    return out

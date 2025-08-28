import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from ai_trader.features.indicators import ema, realized_vol, volume_z
from ai_trader.strategies.minervini import minervini_compliance

class TradingEnv(gym.Env):
    """이산 행동 {-1,0,+1} 목표 포지션.
    보상: 수익 - 수수료/슬리피지 - 리스크 - 펀딩 + Minervini/ VCP shaping
    Streamlit 연동: 매 스텝 히스토리 기록, get_history_df() 제공
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, df: pd.DataFrame, window=64, fee=0.0004, slip_mult=0.5,
                 risk_c=0.05, funding_c=1.0, max_dd_stop=0.25,
                 alpha_compliance=0.0025, beta_violation=0.0035, vcp_gain=0.0010,
                 use_long_only=False, run_id: str | None = None):
        super().__init__()
        self.df = df.copy()

        # 지표/컴플라이언스
        comp = minervini_compliance(self.df)
        self.df = self.df.join(comp, how="left")
        self.df["rv"] = realized_vol(self.df["close"], 30)
        self.df["volz"] = volume_z(self.df["volume"], 50)
        self.df["ema_spread"] = (ema(self.df["close"], 12) - ema(self.df["close"], 26)) / (self.df["close"] + 1e-12)
        self.df["spread_est"] = (self.df["high"] - self.df["low"]) / (self.df["close"] + 1e-12)
        self.df["funding"] = self.df.get("funding", pd.Series(index=self.df.index, dtype=float)).fillna(0.0)

        self.df = self.df.dropna().copy()
        self.window = window
        self.fee, self.slip_mult = fee, slip_mult
        self.risk_c, self.funding_c = risk_c, funding_c
        self.max_dd_stop = max_dd_stop
        self.alpha, self.beta, self.vcp_gain = alpha_compliance, beta_violation, vcp_gain
        self.use_long_only = use_long_only
        self.run_id = run_id or "debug"

        self.features = self.df[[
            "rv","volz","ema_spread","tt_score","vcp_score","rs_pct","mnv_comp","spread_est","funding"
        ]].astype(np.float32).values
        self.close = self.df["close"].values.astype(np.float32)

        self.n_feat = self.features.shape[1]
        self.observation_space = spaces.Box(low=-5, high=5, shape=(self.n_feat*self.window + 2,), dtype=np.float32)
        self.action_space = spaces.Discrete(3 if not use_long_only else 2)  # {-1,0,1} or {0,1}

        self.reset(seed=None)

    def _obs(self):
        f = self.features[self.idx-self.window:self.idx].reshape(-1)
        return np.concatenate([f, np.array([self.pos, self.equity], dtype=np.float32)])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.idx = max(self.window+1, 220)
        self.start_equity = 1.0
        self.equity = 1.0
        self.peak = 1.0
        self.pos = 0
        self.history = []  # ← Streamlit용
        return self._obs(), {}

    def step(self, action):
        # 목표 포지션
        target_pos = (1 if action==1 else 0) if self.use_long_only else (int(action) - 1)

        prev_pos = self.pos
        turn = abs(target_pos - prev_pos)
        fee_cost = self.fee * turn
        slip_cost = self.slip_mult * np.clip(self.df["spread_est"].values[self.idx], 0, 0.005) * turn

        ret = (self.close[self.idx] / self.close[self.idx-1] - 1.0)
        rv = float(self.df["rv"].values[self.idx])
        funding = float(self.df["funding"].values[self.idx])
        comp = float(self.df["mnv_comp"].values[self.idx])
        vcp = float(self.df["vcp_score"].values[self.idx])

        pnl = prev_pos * ret
        risk_pen = self.risk_c * rv * (prev_pos**2)
        fund_pen = self.funding_c * abs(prev_pos) * funding / 3.0

        comp_bonus = self.alpha * comp * max(prev_pos, 0)
        comp_pen   = self.beta  * (1.0 - comp) * max(prev_pos, 0)
        vcp_bonus  = self.vcp_gain * vcp * max(prev_pos, 0)

        reward = pnl - fee_cost - slip_cost - risk_pen - fund_pen + comp_bonus - comp_pen + vcp_bonus

        self.pos = target_pos
        self.equity *= (1.0 + reward)
        self.peak = max(self.peak, self.equity)
        dd = 1.0 - (self.equity / self.peak + 1e-12)
        self.idx += 1

        done = (self.idx >= len(self.close)-1) or (dd >= self.max_dd_stop) or (self.equity <= 0.6)
        info = {"equity": self.equity, "pos": self.pos, "ret": ret, "comp": comp, "vcp": vcp, "dd": dd}

        # 히스토리 기록 (equity 포함!)
        ts = self.df.index[min(self.idx, len(self.df.index)-1)]
        self.history.append({
            "datetime": ts.isoformat(),
            "pos_prev": prev_pos, "pos_now": self.pos,
            "close": float(self.close[self.idx-1]),
            "ret_bar": float(ret),
            "reward": float(reward),
            "equity": float(self.equity),
            "rv": float(rv), "funding": float(funding),
            "mnv_comp": float(comp), "vcp": float(vcp),
            "dd": float(dd)
        })

        return self._obs(), float(reward), done, False, info

    def render(self):
        print(f"t={self.idx}, equity={self.equity:.4f}, pos={self.pos}")

    def get_history_df(self) -> pd.DataFrame:
        if not self.history:
            cols = ["datetime","pos_prev","pos_now","close","ret_bar","reward","equity","rv","funding","mnv_comp","vcp","dd"]
            return pd.DataFrame(columns=cols).set_index(pd.DatetimeIndex([], name="datetime"))
        df = pd.DataFrame(self.history)
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        return df.set_index("datetime").sort_index()

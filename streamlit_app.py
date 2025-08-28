# streamlit_app.py
# Expert dashboard for AI Trader RL (Minervini-shaped)
# Drop into the project root (same level as results/, configs/)
# Run with:  streamlit run streamlit_app.py

from __future__ import annotations
import os
import json
import time
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import pandas as pd
import numpy as np
import os

# ... 기존 유틸들 위/아래 아무 곳에 추가 ...


@st.cache_data(show_spinner=False)
def read_csv_tail(path: str, n_rows: int = 200_000, usecols=None) -> pd.DataFrame:
    """
    큰 CSV에서 끝부분 N행만 읽어온다 (chunksize로 스트리밍).
    usecols 지정하면 더 빨라진다.
    """
    if not os.path.exists(path):
        return pd.DataFrame()
    it = pd.read_csv(path, usecols=usecols, chunksize=50_000)
    chunks = []
    total = 0
    for chunk in it:
        chunks.append(chunk)
        total += len(chunk)
        # 메모리 보호: 너무 많이 쌓이면 앞부분 버림
        while sum(len(c) for c in chunks) > n_rows * 1.5:
            chunks.pop(0)
    if not chunks:
        return pd.DataFrame()
    df = pd.concat(chunks, ignore_index=True)
    # tail n_rows
    if len(df) > n_rows:
        df = df.iloc[-n_rows:]
    # datetime 정규화
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce", utc=True)
        df = df.set_index("datetime").sort_index()
    return df


# -------------------------
# Helpers
# -------------------------
RESULTS_DIR = "results"


@st.cache_data(show_spinner=False)
def list_runs(base: str = RESULTS_DIR) -> list[str]:
    if not os.path.isdir(base):
        return []
    return sorted(
        [
            d
            for d in os.listdir(base)
            if d.startswith("run-") and os.path.isdir(os.path.join(base, d))
        ]
    )


@st.cache_data(show_spinner=False)
def read_csv_safely(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
        # datetime normalization if present
        for col in ("datetime", "ts", "time"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
        if "datetime" in df.columns:
            df = df.set_index("datetime").sort_index()
        return df
    except Exception as e:
        st.warning(f"Failed to read {path}: {e}")
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def read_json_safely(path: str) -> Dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        st.warning(f"Failed to read {path}: {e}")
        return {}


@st.cache_data(show_spinner=False)
def compute_metrics_from_equity(eq: pd.Series) -> Dict[str, float]:
    if eq.empty or eq.shape[0] < 2:
        return {}
    eq = eq.dropna()
    ret = eq.pct_change().fillna(0.0)
    cum_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    peak = eq.cummax()
    dd = (peak - eq) / (peak + 1e-12)
    mdd = float(dd.max())
    if eq.index.freq is not None:
        # minutes per bar if freq is fixed
        dt_min = eq.index.freq.delta.total_seconds() / 60.0
    else:
        # infer from first two points
        dt_min = (eq.index[1] - eq.index[0]).total_seconds() / 60.0
    bars_per_year = int((60.0 / dt_min) * 24 * 365)
    ann_return = float((1 + ret.mean()) ** bars_per_year - 1)
    ann_vol = float(ret.std() * np.sqrt(bars_per_year))
    sharpe = float(ann_return / (ann_vol + 1e-12))
    calmar = float(ann_return / (mdd + 1e-12))
    return {
        "cum_return": cum_return,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "calmar": calmar,
        "bars_per_year_est": bars_per_year,
    }


# -------------------------
# Sidebar Controls
# -------------------------
st.set_page_config(page_title="AI Trader RL – Expert Dashboard", layout="wide")
st.title("AI Trader RL · Minervini‑shaped RL Dashboard")

with st.sidebar:
    st.header("Run selector")
    runs = list_runs()
    if not runs:
        st.info(
            "results/ 폴더에 run-* 디렉토리가 없습니다. 학습/백테스트를 먼저 실행하세요."
        )
    run = st.selectbox("Select a run", runs, index=(len(runs) - 1) if runs else 0)
    rdir = os.path.join(RESULTS_DIR, run) if run else None

    st.divider()
    st.header("Options")
    auto_refresh = st.toggle(
        "Auto refresh", value=False, help="주기적으로 결과 파일을 다시 로드합니다."
    )
    refresh_sec = st.number_input(
        "Refresh interval (sec)", min_value=5, max_value=120, value=15, step=5
    )
    if auto_refresh:
        st.rerun()

    st.caption(f"Base: {RESULTS_DIR} / Selected: {run}")

# optional light auto-refresh (without flicker)
if auto_refresh:
    st.autorefresh(interval=refresh_sec * 1000, key=f"autorefresh-{run}")

# -------------------------
# Load artifacts
# -------------------------
if rdir:
    hist_path = os.path.join(rdir, "history.csv")
    metrics_path = os.path.join(rdir, "metrics.json")
    train_log_path = os.path.join(rdir, "train_log.csv")
    cfg_snap_path = os.path.join(
        rdir, "config_snapshot.json"
    )  # optional if you save one

    hist = read_csv_safely(hist_path)
    metrics = read_json_safely(metrics_path)
    train_log = read_csv_safely(train_log_path)
    cfg_snap = read_json_safely(cfg_snap_path)
else:
    hist = pd.DataFrame()
    metrics = {}
    train_log = pd.DataFrame()
    cfg_snap = {}

# -------------------------
# Overview / KPIs
# -------------------------
st.subheader("Overview · KPIs")
cols = st.columns(6)
if not metrics and not hist.empty:
    metrics = compute_metrics_from_equity(hist.get("equity", pd.Series(dtype=float)))


def fmt_pct(x):
    return "—" if x is None else f"{x*100:.2f}%"


cols[0].metric("Cum. Return", fmt_pct(metrics.get("cum_return")))
cols[1].metric("Ann. Return", fmt_pct(metrics.get("ann_return")))
cols[2].metric("Ann. Vol", fmt_pct(metrics.get("ann_vol")))
cols[3].metric("Sharpe", f"{metrics.get('sharpe', np.nan):.2f}" if metrics else "—")
cols[4].metric("Max DD", fmt_pct(metrics.get("max_drawdown")))
cols[5].metric("Calmar", f"{metrics.get('calmar', np.nan):.2f}" if metrics else "—")

# -------------------------
# Tabs
# -------------------------
_tabs = st.tabs(
    [
        "Equity & Drawdown",
        "Rolling Stats",
        "Positions & Signals",
        "Trades",
        "Training Logs",
        "Artifacts",
    ]
)

# 1) Equity & Drawdown
with _tabs[0]:
    st.markdown("### Equity curve")
    if hist.empty or "equity" not in hist.columns:
        st.info("history.csv를 찾지 못했거나 'equity' 컬럼이 없습니다.")
    else:
        fig = px.line(hist, y="equity", title=f"Equity · {run}")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Drawdown")
        peak = hist["equity"].cummax()
        dd = (peak - hist["equity"]) / (peak + 1e-12)
        fig2 = px.line(dd, title="Drawdown")
        fig2.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig2, use_container_width=True)

        st.markdown("### Equity table (tail)")
        st.dataframe(hist.tail(200), use_container_width=True)

# 2) Rolling Stats
with _tabs[1]:
    st.markdown("### Rolling performance & risk")
    if hist.empty or "equity" not in hist.columns:
        st.info("history.csv가 비어있습니다.")
    else:
        # rolling return (k bars)
        k = st.slider(
            "Rolling window (bars)",
            min_value=24,
            max_value=24 * 14,
            value=24 * 7,
            step=24,
            help="시간봉 기준 1일=24",
        )
        eq = hist["equity"].dropna()
        ret = eq.pct_change().fillna(0)
        roll_ret = (1 + ret).rolling(k).apply(np.prod, raw=True) - 1
        roll_vol = ret.rolling(k).std() * np.sqrt(k)
        roll_sharpe = (roll_ret / (roll_vol + 1e-12)).replace([np.inf, -np.inf], np.nan)

        c1, c2 = st.columns(2)
        fig_r = px.line(roll_ret, title=f"Rolling {k}‑bar Return")
        fig_r.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
        c1.plotly_chart(fig_r, use_container_width=True)

        fig_v = px.line(roll_vol, title=f"Rolling {k}‑bar Volatility")
        fig_v.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
        c2.plotly_chart(fig_v, use_container_width=True)

        st.markdown("### Rolling Sharpe")
        fig_s = px.line(roll_sharpe, title=f"Rolling {k}‑bar Sharpe")
        fig_s.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_s, use_container_width=True)

# 3) Positions & Signals
with _tabs[2]:
    st.markdown("### Position / Signal diagnostics")
    if hist.empty:
        st.info("history.csv가 비어있습니다.")
    else:
        # We expect pos_prev, pos_now, rv, funding, mnv_comp, vcp, close
        have_cols = set(hist.columns)
        needed = {"pos_now", "close", "rv", "funding", "mnv_comp", "vcp"}
        missing = needed - have_cols
        if missing:
            st.warning(
                f"다음 컬럼이 없어 간단 히트맵/산점도만 표시합니다: {sorted(missing)}"
            )

        # Position step plot
        if "pos_now" in hist.columns:
            figp = go.Figure()
            figp.add_trace(
                go.Scatter(
                    x=hist.index,
                    y=hist["pos_now"],
                    mode="lines",
                    line=dict(shape="hv"),  # 수평→수직으로 꺾이는 step 모양
                    name="pos_now",
                )
            )
            figp.update_layout(
                title="Position (−1/0/+1)",
                height=280,
                yaxis=dict(dtick=1, tickmode="linear"),
                margin=dict(l=10, r=10, t=40, b=10),
                showlegend=False,
            )
            st.plotly_chart(figp, use_container_width=True)

        c1, c2 = st.columns(2)
        if {"close", "mnv_comp"}.issubset(hist.columns):
            fig_sc = go.Figure()
            fig_sc.add_trace(
                go.Scatter(x=hist.index, y=hist["close"], name="close", yaxis="y1")
            )
            fig_sc.add_trace(
                go.Scatter(
                    x=hist.index, y=hist["mnv_comp"], name="mnv_comp (0-1)", yaxis="y2"
                )
            )
            fig_sc.update_layout(
                title="Close vs Minervini compliance",
                height=320,
                yaxis=dict(title="close"),
                yaxis2=dict(
                    title="mnv_comp", overlaying="y", side="right", rangemode="tozero"
                ),
            )
            c1.plotly_chart(fig_sc, use_container_width=True)
        if {"vcp"}.issubset(hist.columns):
            c2.plotly_chart(
                px.line(hist, y="vcp", title="VCP score"), use_container_width=True
            )

        st.markdown("### Turnover / Action counts")
        if {"pos_prev", "pos_now"}.issubset(hist.columns):
            turns = (hist["pos_now"] != hist["pos_prev"]).astype(int)
            daily_turns = turns.resample("1D").sum()
            fig_t = px.bar(daily_turns, title="Daily number of position changes")
            fig_t.update_layout(height=260, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_t, use_container_width=True)

# 4) Trades (paper/live)
with _tabs[3]:
    st.markdown("### Trade log (optional)")
    # Convention: live_trades.csv at project root or run dir
    trade_paths = [
        os.path.join(rdir or "", "live_trades.csv"),
        os.path.join(RESULTS_DIR, "live_trades.csv"),
    ]
    tdf = pd.DataFrame()
    for tp in trade_paths:
        if os.path.exists(tp):
            tmp = read_csv_safely(tp)
            if not tmp.empty:
                tdf = tmp
                break
    if tdf.empty:
        st.info(
            "live_trades.csv를 찾지 못했습니다. trade.py에서 체결 로그 저장을 활성화하세요."
        )
    else:
        st.dataframe(tdf.sort_index().tail(200), use_container_width=True)
        if {"px"}.issubset(tdf.columns):
            st.plotly_chart(
                px.line(tdf, y="px", title="Trade price timeline"),
                use_container_width=True,
            )

# 5) Training Logs
with _tabs[4]:
    st.markdown("### Training progress")

    # 파일 목록(로테이션 지원)
    log_candidates = []
    if rdir and os.path.isdir(rdir):
        for name in sorted(os.listdir(rdir)):
            if name.startswith("train_log") and name.endswith(".csv"):
                log_candidates.append(os.path.join(rdir, name))

    if not log_candidates:
        st.info("train_log*.csv가 없습니다. TrainLoggerCallback을 확인하세요.")
    else:
        # 옵션: 최근 파일만 / 전체 합치기
        mode = st.radio(
            "파일 선택", ["최근 파일만", "모든 파일 합치기"], horizontal=True
        )
        max_rows = st.number_input(
            "최대 로드 행 수 (큰 값일수록 느려짐)",
            min_value=20_000,
            max_value=1_000_000,
            value=200_000,
            step=20_000,
        )
        use_webgl = st.toggle("WebGL 렌더링 사용", value=True)

        if mode == "최근 파일만":
            sel_files = [log_candidates[-1]]
        else:
            sel_files = log_candidates

        # 필요한 컬럼만 읽기
        usecols = [
            "timesteps",
            "time_sec",
            "ep_rew_mean",
            "ep_len_mean",
            "loss_policy",
            "loss_value",
            "loss_ent",
        ]
        tdf_list = []
        for fpath in sel_files:
            tail = read_csv_tail(
                fpath, n_rows=max_rows // len(sel_files), usecols=usecols
            )
            if not tail.empty:
                tdf_list.append(tail.reset_index(drop=True))
        train_log = (
            pd.concat(tdf_list, ignore_index=True)
            if tdf_list
            else pd.DataFrame(columns=usecols)
        )

        if train_log.empty:
            st.info("불러올 학습 로그가 없습니다.")
        else:
            # 다운샘플 (최대 포인트 제한)
            max_points = st.slider(
                "그래프 최대 포인트 수", 1_000, 50_000, 10_000, step=1_000
            )
            if len(train_log) > max_points:
                # 등간격 인덱스만 선택
                idx = np.linspace(0, len(train_log) - 1, num=max_points, dtype=int)
                plot_df = train_log.iloc[idx].copy()
            else:
                plot_df = train_log

            st.dataframe(plot_df.tail(200), use_container_width=True)

            # 에피소드 리워드
            render_mode = "webgl" if use_webgl else None
            if "ep_rew_mean" in plot_df.columns:
                fig1 = px.line(
                    plot_df,
                    x="timesteps",
                    y="ep_rew_mean",
                    title="Episode reward (mean) vs timesteps",
                    render_mode=render_mode,
                )
                st.plotly_chart(fig1, use_container_width=True)

            # 손실 곡선
            ycols = [
                c
                for c in ["loss_policy", "loss_value", "loss_ent"]
                if c in plot_df.columns
            ]
            if ycols:
                fig2 = px.line(
                    plot_df,
                    x="timesteps",
                    y=ycols,
                    title="Training losses",
                    render_mode=render_mode,
                )
                st.plotly_chart(fig2, use_container_width=True)

# 6) Artifacts & uploads
with _tabs[5]:
    st.markdown("### Run artifacts")
    colA, colB = st.columns([2, 1])

    with colA:
        st.write("**Run directory**:", rdir or "—")
        st.write("**Available files:**")
        if rdir and os.path.isdir(rdir):
            files = sorted(os.listdir(rdir))
            st.code("\n".join(files))
        else:
            st.write("—")

    with colB:
        st.write("**Config snapshot** (optional)")
        if cfg_snap:
            st.json(cfg_snap)
        else:
            st.caption(
                "config_snapshot.json이 없으면 빈칸입니다. train/backtest 시 저장을 권장합니다."
            )

    st.markdown("### Upload an external history.csv for quick view")
    up = st.file_uploader("Upload history.csv", type=["csv"])
    if up is not None:
        udf = pd.read_csv(up)
        if "datetime" in udf.columns:
            udf["datetime"] = pd.to_datetime(udf["datetime"], utc=True)
            udf = udf.set_index("datetime").sort_index()
        st.dataframe(udf.head(50), use_container_width=True)
        if "equity" in udf.columns:
            st.plotly_chart(
                px.line(udf, y="equity", title="Uploaded · Equity"),
                use_container_width=True,
            )

st.caption("© AI Trader RL Dashboard · Streamlit · Plotly · Minervini‑shaped")

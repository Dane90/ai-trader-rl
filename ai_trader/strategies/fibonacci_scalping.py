import pandas as pd
import numpy as np

def fibonacci_levels(high: float, low: float) -> dict[str, float]:
    """
    Compute basic Fibonacci retracement levels given a local high and low.

    Parameters
    ----------
    high : float
        The highest price in the lookback period.
    low : float
        The lowest price in the lookback period.

    Returns
    -------
    dict[str, float]
        A dictionary mapping ratio names to price levels.
    """
    diff = high - low
    return {
        "0.0": low,
        "0.236": high - diff * 0.236,
        "0.382": high - diff * 0.382,
        "0.5": high - diff * 0.5,
        "0.618": high - diff * 0.618,
        "1.0": high,
    }


def fibonacci_scalping_strategy(
    df: pd.DataFrame,
    lookback: int = 60,
    ma_fast_win: int = 5,
    ma_slow_win: int = 20,
    fee_bps: float = 20.0,
) -> dict[str, float]:
    """
    Simple rule-based scalping strategy using Fibonacci retracement and extension levels.

    The strategy operates on intraday 1‑minute OHLCV data.  It looks back a window
    of `lookback` minutes to determine the most recent high and low, then computes
    Fibonacci retracement levels between those extremes.  A short‑term and long‑term
    moving average (MA) define the prevailing trend.  If the short MA is above the
    long MA, the strategy is biased long and will enter long positions near the
    38.2–50 % retracement zone.  Conversely, if the short MA is below the long MA,
    it will enter short positions near the 61.8–50 % zone.  Positions are closed
    either at a profit target (local extension) or a stop (next retracement level).

    Transaction fees are deducted at both entry and exit using `fee_bps` basis points.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame with at least 'open', 'high', 'low', 'close' columns sampled at
        1‑minute intervals and sorted by time ascending.
    lookback : int, optional
        Window (in bars) used to compute local high/low.  Default is 60 (one hour).
    ma_fast_win : int, optional
        Window for the fast moving average.  Default is 5.
    ma_slow_win : int, optional
        Window for the slow moving average.  Default is 20.
    fee_bps : float, optional
        Transaction fee in basis points (1 bp = 0.0001).  A fee of 20 bp means a 0.2 %
        cost per round trip.  Default is 20.0.

    Returns
    -------
    dict[str, float]
        A dictionary with summary statistics: total return, number of trades,
        win ratio, and mean return per trade.
    """
    fee_rate = fee_bps / 10000.0  # convert bps to decimal fraction

    position = 0  # 1 for long, -1 for short, 0 for flat
    entry_price = None
    pnl_list: list[float] = []

    # Precompute moving averages for efficiency
    df = df.copy()
    df["ma_fast"] = df["close"].rolling(ma_fast_win).mean()
    df["ma_slow"] = df["close"].rolling(ma_slow_win).mean()

    # Iterate over bars starting after lookback and MA windows
    for i in range(max(lookback, ma_slow_win), len(df)):
        price = df["close"].iloc[i]
        ma_fast = df["ma_fast"].iloc[i]
        ma_slow = df["ma_slow"].iloc[i]

        # Compute local high/low and Fibonacci levels
        high = df["high"].iloc[i - lookback : i].max()
        low = df["low"].iloc[i - lookback : i].min()
        levels = fibonacci_levels(high, low)
        diff = high - low

        # Determine bias/trend
        trend_up = ma_fast > ma_slow
        trend_down = ma_fast < ma_slow

        if position == 0:
            # No open position; look for entry
            if trend_up:
                # Long bias: enter near 38.2–50 % retracement
                if levels["0.5"] <= price <= levels["0.382"]:
                    position = 1
                    entry_price = price
            elif trend_down:
                # Short bias: enter near 50–61.8 % retracement
                if levels["0.382"] <= price <= levels["0.618"]:
                    position = -1
                    entry_price = price
        else:
            # Manage open position
            if position == 1:
                # Long: take profit at extension or stop at deeper retracement
                profit_target = high + diff * 0.618  # 161.8 % extension
                stop_loss = levels["0.618"]
                if price >= profit_target or price <= stop_loss:
                    # Close position
                    raw_return = (price - entry_price) / entry_price
                    pnl_list.append(raw_return - 2 * fee_rate)
                    position = 0
                    entry_price = None
            elif position == -1:
                # Short: profit when price drops to extension; stop at shallower retracement
                profit_target = low - diff * 0.618
                stop_loss = levels["0.382"]
                if price <= profit_target or price >= stop_loss:
                    raw_return = (entry_price - price) / entry_price
                    pnl_list.append(raw_return - 2 * fee_rate)
                    position = 0
                    entry_price = None

    # If still in position at end, close at last price
    if position != 0 and entry_price is not None:
        final_price = df["close"].iloc[-1]
        if position == 1:
            raw_return = (final_price - entry_price) / entry_price
        else:
            raw_return = (entry_price - final_price) / entry_price
        pnl_list.append(raw_return - 2 * fee_rate)

    # Summary statistics
    trades = len(pnl_list)
    total_return = float(np.prod([1 + x for x in pnl_list]) - 1.0) if trades > 0 else 0.0
    wins = sum(1 for x in pnl_list if x > 0)
    win_ratio = wins / trades if trades > 0 else 0.0
    avg_return = float(np.mean(pnl_list)) if trades > 0 else 0.0
    return {
        "total_return": total_return,
        "num_trades": trades,
        "win_ratio": win_ratio,
        "avg_return_per_trade": avg_return,
    }


def fibonacci_scalping_backtest(
    df: pd.DataFrame,
    lookback: int = 60,
    ma_fast_win: int = 5,
    ma_slow_win: int = 20,
    fee_bps: float = 20.0,
) -> pd.DataFrame:
    """
    Run a bar‑by‑bar backtest of the Fibonacci scalping strategy.

    This function produces a history DataFrame compatible with the Streamlit
    dashboard used in ai‑trader‑rl.  Each row corresponds to a bar in the input
    data and contains the previous position, the updated position, bar return,
    net reward (after transaction costs), and cumulative equity.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame with at least 'open', 'high', 'low', 'close' columns sampled at
        1‑minute intervals, sorted by time ascending, and indexed by datetime.
    lookback : int
        Number of bars used to compute the local high/low range for Fibonacci levels.
    ma_fast_win : int
        Window for the fast moving average.
    ma_slow_win : int
        Window for the slow moving average.
    fee_bps : float
        Transaction cost in basis points (round‑turn).  A value of 20 means 20 bps (0.2 %).

    Returns
    -------
    pandas.DataFrame
        History with columns:
        - datetime (index)
        - pos_prev: previous position (−1, 0, +1)
        - pos_now: new position after decision
        - close: closing price for the bar
        - ret_bar: raw return of the bar (close_t / close_{t-1} − 1)
        - reward: net return including transaction cost for position changes
        - equity: cumulative equity, starting at 1.0
    """
    if df.index.name is None or df.index.name != "datetime":
        # ensure datetime index
        if "datetime" in df.columns:
            df = df.copy()
            df["datetime"] = pd.to_datetime(df["datetime"])
            df = df.set_index("datetime").sort_index()
        else:
            raise ValueError("DataFrame must have a datetime index or a 'datetime' column")

    fee_rate = fee_bps / 10000.0
    df = df.copy()
    df["ma_fast"] = df["close"].rolling(ma_fast_win).mean()
    df["ma_slow"] = df["close"].rolling(ma_slow_win).mean()

    position = 0
    entry_price: float | None = None
    equity = 1.0
    history = []

    for i in range(max(lookback, ma_slow_win), len(df)):
        ts = df.index[i]
        price = float(df["close"].iloc[i])
        prev_price = float(df["close"].iloc[i - 1])
        ma_fast = df["ma_fast"].iloc[i]
        ma_slow = df["ma_slow"].iloc[i]
        ret_bar = (price / prev_price) - 1.0

        # compute high/low range for Fibonacci levels
        high = float(df["high"].iloc[i - lookback : i].max())
        low = float(df["low"].iloc[i - lookback : i].min())
        levels = fibonacci_levels(high, low)
        diff = high - low

        # Determine trend
        trend_up = ma_fast > ma_slow
        trend_down = ma_fast < ma_slow
        pos_prev = position

        # Determine new position
        pos_now = pos_prev
        if pos_prev == 0:
            if trend_up and levels["0.5"] <= price <= levels["0.382"]:
                pos_now = 1
                entry_price = price
            elif trend_down and levels["0.382"] <= price <= levels["0.618"]:
                pos_now = -1
                entry_price = price
        else:
            if pos_prev == 1:
                profit_target = high + diff * 0.618
                stop_loss = levels["0.618"]
                if price >= profit_target or price <= stop_loss:
                    pos_now = 0
            else:
                profit_target = low - diff * 0.618
                stop_loss = levels["0.382"]
                if price <= profit_target or price >= stop_loss:
                    pos_now = 0
            if pos_now == 0:
                entry_price = None

        # Compute reward: PnL from previous position
        pnl = pos_prev * ret_bar
        turn = abs(pos_now - pos_prev)
        reward = pnl - fee_rate * turn * 2  # pay round‑turn cost when switching
        equity *= (1.0 + reward)

        history.append({
            "datetime": ts,
            "pos_prev": pos_prev,
            "pos_now": pos_now,
            "close": price,
            "ret_bar": ret_bar,
            "reward": reward,
            "equity": equity,
        })
        position = pos_now

    hist_df = pd.DataFrame(history)
    hist_df.set_index("datetime", inplace=True)
    return hist_df


if __name__ == "__main__":
    # Example usage: read data and run strategy
    import sys

    if len(sys.argv) < 2:
        print("Usage: python fibonacci_scalping.py path_to_csv")
        sys.exit(1)
    path = sys.argv[1]
    data = pd.read_csv(path)
    # Ensure datetime index if available
    if "datetime" in data.columns:
        data["datetime"] = pd.to_datetime(data["datetime"])
        data = data.sort_values("datetime").reset_index(drop=True)
    results = fibonacci_scalping_strategy(data)
    print(results)
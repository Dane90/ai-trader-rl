"""
Enhanced Fibonacci Confluence Scalping Strategy
================================================

This module implements a rule‑based scalping strategy for high‑frequency trading
using 1‑minute OHLCV data.  It combines Fibonacci retracement and extension
levels with multiple technical indicators (moving averages, RSI and ATR) to
filter trades and manage risk.  The strategy is inspired by research and
articles suggesting that Fibonacci levels are most effective when used in
conjunction with other indicators and proper risk management.  In particular,
investigations highlight that confluence with moving averages and momentum
indicators improves signal quality and that traders should wait for
confirmation (e.g., a moving‑average crossover and uptick in volume) before
entering positions【353039060634818†L442-L453】【353039060634818†L518-L521】.  It also
advises setting stops at swing lows or using ATR‑based stop placement and using
Fibonacci extensions to determine profit targets【353039060634818†L518-L521】.  Another
article notes that using Fibonacci levels with other technical indicators like
MACD, RSI or moving averages helps create a more well‑rounded plan and that
Fibonacci is not a stand‑alone strategy【330617521430718†L195-L210】【330617521430718†L244-L250】.

The strategy works as follows:

1. **Trend Filter**: Identify the prevailing trend by comparing a fast
   exponential moving average (EMA) to a slower EMA.  If the fast EMA is above
   the slow EMA, the market is considered in an uptrend; if below, a downtrend.

2. **Fibonacci Levels**: Calculate the recent swing high and low over a
   lookback window (e.g., last 60 candles).  Compute Fibonacci retracement
   levels (38.2%, 50%, 61.8%) relative to the swing.  For long setups,
   retracements are measured as `(swing_high - swing_low) * level` below the
   high.  For short setups, retracements are measured above the low.

3. **Momentum Confirmation**: Use the Relative Strength Index (RSI) to confirm
   momentum.  Only buy when RSI is below a threshold (e.g., 40) and sell when
   RSI is above a threshold (e.g., 60) to avoid trading against overbought or
   oversold conditions.

4. **Risk Management**: Use the Average True Range (ATR) to set the stop loss
   1.5×ATR away from the entry price.  The profit target is set at the 161.8%
   Fibonacci extension (i.e., `swing_high + 1.618 * swing_range` for long
   trades, or `swing_low - 1.618 * swing_range` for shorts).  If the trend
   reverses (fast EMA crossing the slow EMA in the opposite direction), the
   trade is closed early.

5. **Transaction Costs**: Each trade incurs a round‑trip fee equal to the
   specified basis‑points fee (e.g., 20 bp = 0.002).  Returns are adjusted
   accordingly.

The function `fibonacci_confluence_scalping_strategy` accepts a pandas
DataFrame containing OHLCV data with a one‑minute frequency and returns a
dictionary of performance metrics and a detailed history DataFrame that can be
used for plotting equity curves or further analysis.

Example usage:

```python
import pandas as pd
from fibonacci_confluence_scalping import fibonacci_confluence_scalping_strategy

# df must contain columns ['open', 'high', 'low', 'close', 'volume'] with a
# datetime index or a 'datetime' column.
results = fibonacci_confluence_scalping_strategy(df)
print(results['metrics'])
results['history'].to_csv('history.csv', index=False)
```

"""

import numpy as np
import pandas as pd
from typing import Dict, Any


def _ema(series: pd.Series, span: int) -> pd.Series:
    """Helper to compute exponential moving average."""
    return series.ewm(span=span, adjust=False).mean()


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute the Relative Strength Index (RSI)."""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute the Average True Range (ATR)."""
    high = df['high']
    low = df['low']
    close = df['close']
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    return atr


def fibonacci_confluence_scalping_strategy(
    df: pd.DataFrame,
    lookback: int = 60,
    ma_fast: int = 20,
    ma_slow: int = 50,
    atr_period: int = 14,
    rsi_period: int = 14,
    rsi_buy: float = 40.0,
    rsi_sell: float = 60.0,
    fee_bps: float = 20.0,
    extension_ratio: float = 1.618,
    stop_mult: float = 1.5,
) -> Dict[str, Any]:
    """
    Execute the Fibonacci confluence scalping strategy on a minute‑level OHLCV
    DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns ['open','high','low','close','volume'], indexed
        by datetime or containing a 'datetime' column.  If a 'datetime' column
        exists, it will be used and then removed for internal processing.
    lookback : int, optional
        Number of bars to look back for swing high and low calculation.
    ma_fast : int, optional
        Window length for the fast EMA used in trend detection.
    ma_slow : int, optional
        Window length for the slow EMA used in trend detection.
    atr_period : int, optional
        Window length for ATR calculation.
    rsi_period : int, optional
        Window length for RSI calculation.
    rsi_buy : float, optional
        RSI threshold for buying (momentum oversold level).
    rsi_sell : float, optional
        RSI threshold for selling (momentum overbought level).
    fee_bps : float, optional
        Round‑trip transaction cost expressed in basis points (e.g., 20 for 20 bp).
    extension_ratio : float, optional
        Fibonacci extension ratio used for the profit target (default 1.618).
    stop_mult : float, optional
        Multiplier on ATR to determine the stop loss distance.

    Returns
    -------
    Dict[str, Any]
        A dictionary with 'metrics' summarizing performance and 'history'
        containing detailed bar‑by‑bar results (datetime, price, position, PnL,
        etc.).
    """
    # Ensure a datetime index for time series operations
    data = df.copy()
    if 'datetime' in data.columns:
        data.set_index('datetime', inplace=True)
    # Compute indicators
    data['ema_fast'] = _ema(data['close'], ma_fast)
    data['ema_slow'] = _ema(data['close'], ma_slow)
    data['rsi'] = _rsi(data['close'], rsi_period)
    data['atr'] = _atr(data, atr_period)

    # Initialize trading state
    position = 0  # 1 for long, -1 for short, 0 flat
    entry_price = None
    stop_price = None
    target_price = None
    entry_index = None
    returns = []

    # Prepare history list
    history_records = []
    fee_rate = fee_bps / 10000.0

    for i in range(max(lookback, ma_slow, atr_period, rsi_period) + 1, len(data)):
        row = data.iloc[i]
        price = row['close']
        atr = row['atr']
        ema_fast = row['ema_fast']
        ema_slow = row['ema_slow']
        rsi_val = row['rsi']
        # Determine swing high/low
        window = data.iloc[i - lookback:i]
        swing_high = window['high'].max()
        swing_low = window['low'].min()
        swing_range = swing_high - swing_low
        # Compute Fibonacci retracement levels
        # For an uptrend, retracements measured from swing_high downward
        fib_0382 = swing_high - swing_range * 0.382
        fib_0500 = swing_high - swing_range * 0.500
        fib_0618 = swing_high - swing_range * 0.618
        # For a downtrend, retracements measured from swing_low upward
        fib_down_0382 = swing_low + swing_range * 0.382
        fib_down_0500 = swing_low + swing_range * 0.500
        fib_down_0618 = swing_low + swing_range * 0.618
        # Determine trend
        trend_up = ema_fast > ema_slow
        trend_down = ema_fast < ema_slow

        # Manage existing position
        if position != 0:
            exit_flag = False
            if position == 1:
                # Check profit target and stop loss
                if price >= target_price:
                    exit_flag = True
                elif price <= stop_price:
                    exit_flag = True
                # Early exit if trend reverses
                elif trend_down:
                    exit_flag = True
                if exit_flag:
                    gross_return = (price - entry_price) / entry_price
                    net_return = gross_return - 2 * fee_rate
                    returns.append(net_return)
                    position = 0
                    entry_price = None
                    stop_price = None
                    target_price = None
            else:  # position == -1
                if price <= target_price:
                    exit_flag = True
                elif price >= stop_price:
                    exit_flag = True
                elif trend_up:
                    exit_flag = True
                if exit_flag:
                    gross_return = (entry_price - price) / entry_price
                    net_return = gross_return - 2 * fee_rate
                    returns.append(net_return)
                    position = 0
                    entry_price = None
                    stop_price = None
                    target_price = None

        # Generate new entry signals if flat
        if position == 0:
            # Long entry
            if trend_up and price <= fib_0500 and price >= fib_0618 and rsi_val <= rsi_buy:
                position = 1
                entry_price = price
                entry_index = data.index[i]
                stop_price = entry_price - stop_mult * atr
                target_price = swing_high + swing_range * extension_ratio
            # Short entry
            elif trend_down and price >= fib_down_0500 and price <= fib_down_0618 and rsi_val >= rsi_sell:
                position = -1
                entry_price = price
                entry_index = data.index[i]
                stop_price = entry_price + stop_mult * atr
                target_price = swing_low - swing_range * extension_ratio

        # Record history
        history_records.append({
            'datetime': data.index[i],
            'close': price,
            'ema_fast': ema_fast,
            'ema_slow': ema_slow,
            'rsi': rsi_val,
            'atr': atr,
            'swing_high': swing_high,
            'swing_low': swing_low,
            'fib0382': fib_0382,
            'fib0500': fib_0500,
            'fib0618': fib_0618,
            'fib_down_0382': fib_down_0382,
            'fib_down_0500': fib_down_0500,
            'fib_down_0618': fib_down_0618,
            'position': position,
            'entry_price': entry_price,
            'stop_price': stop_price,
            'target_price': target_price,
        })

    # If still in a position at the end, close it at the final price
    if position != 0 and entry_price is not None:
        final_price = data['close'].iloc[-1]
        if position == 1:
            gross_return = (final_price - entry_price) / entry_price
        else:
            gross_return = (entry_price - final_price) / entry_price
        net_return = gross_return - 2 * fee_rate
        returns.append(net_return)
    # Compute performance metrics
    total_return = np.prod([1 + r for r in returns]) - 1 if returns else 0
    num_trades = len(returns)
    win_trades = sum(r > 0 for r in returns)
    win_ratio = win_trades / num_trades if num_trades > 0 else 0
    avg_return = np.mean(returns) if returns else 0
    metrics = {
        'total_return': total_return,
        'num_trades': num_trades,
        'win_ratio': win_ratio,
        'avg_return_per_trade': avg_return,
    }
    history_df = pd.DataFrame(history_records)
    return {
        'metrics': metrics,
        'history': history_df,
    }

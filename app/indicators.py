"""Pure NumPy/Pandas multi-indicator technical suite and price-action pattern helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_ema(series: pd.Series, period: int) -> pd.Series:
    """Compute Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def compute_sma(series: pd.Series, period: int) -> pd.Series:
    """Compute Simple Moving Average."""
    return series.rolling(window=period, min_periods=1).mean()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's Relative Strength Index safely for flat or trending series."""
    delta = close.diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)

    avg_gain = gains.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    rsi = rsi.where(~both_zero, 50.0)
    only_gain = (avg_loss == 0.0) & (avg_gain > 0.0)
    rsi = rsi.where(~only_gain, 100.0)
    return rsi.fillna(50.0)


def compute_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute MACD line, signal line, and histogram."""
    ema_fast = compute_ema(close, fast)
    ema_slow = compute_ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = compute_ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger_bands(
    close: pd.Series,
    period: int = 20,
    std_mult: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Compute Bollinger mid, upper, lower, and width percentage."""
    mid = close.rolling(window=period, min_periods=period).mean()
    std = close.rolling(window=period, min_periods=period).std(ddof=0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    width_pct = ((upper - lower) / mid.replace(0.0, np.nan)) * 100.0
    return mid, upper, lower, width_pct.fillna(0.0)


def compute_stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int = 14,
    d_period: int = 3,
    smooth_k: int = 3,
) -> tuple[pd.Series, pd.Series]:
    """Compute slow Stochastic %K and %D oscillators."""
    lowest_low = low.rolling(window=k_period, min_periods=k_period).min()
    highest_high = high.rolling(window=k_period, min_periods=k_period).max()
    denom = (highest_high - lowest_low).replace(0.0, np.nan)
    raw_k = ((close - lowest_low) / denom) * 100.0
    raw_k = raw_k.fillna(50.0)
    stoch_k = raw_k.rolling(window=smooth_k, min_periods=1).mean()
    stoch_d = stoch_k.rolling(window=d_period, min_periods=1).mean()
    return stoch_k, stoch_d


def compute_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Compute Average True Range using Wilder smoothing."""
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return true_range.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean().fillna(0.0)


def compute_adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute Average Directional Index (ADX), +DI, and -DI."""
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0)

    atr = compute_atr(high, low, close, period).replace(0.0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean() / atr
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean() / atr

    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    adx = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return adx.fillna(0.0), plus_di.fillna(0.0), minus_di.fillna(0.0)


def compute_cci(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 20,
) -> pd.Series:
    """Compute Commodity Channel Index (CCI)."""
    tp = (high + low + close) / 3.0
    sma_tp = tp.rolling(window=period, min_periods=period).mean()
    mad = (tp - sma_tp).abs().rolling(window=period, min_periods=period).mean().replace(0.0, np.nan)
    cci = (tp - sma_tp) / (0.015 * mad)
    return cci.fillna(0.0)


def compute_williams_r(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Compute Williams %R oscillator (-100 to 0)."""
    hh = high.rolling(window=period, min_periods=period).max()
    ll = low.rolling(window=period, min_periods=period).min()
    denom = (hh - ll).replace(0.0, np.nan)
    wr = -100.0 * (hh - close) / denom
    return wr.fillna(-50.0)


def compute_roc(close: pd.Series, period: int = 9) -> pd.Series:
    """Compute Rate of Change percentage."""
    prev = close.shift(period).replace(0.0, np.nan)
    return (((close - prev) / prev) * 100.0).fillna(0.0)


def compute_awesome_oscillator(high: pd.Series, low: pd.Series) -> pd.Series:
    """Compute Bill Williams Awesome Oscillator (5/34 SMA of median price)."""
    median = (high + low) / 2.0
    return (compute_sma(median, 5) - compute_sma(median, 34)).fillna(0.0)


def compute_mfi(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Compute Money Flow Index (volume-weighted RSI); returns 50.0 when volume is absent."""
    if (volume <= 0.0).all():
        return pd.Series(50.0, index=close.index)
    tp = (high + low + close) / 3.0
    rmf = tp * volume.clip(lower=0.0)
    delta_tp = tp.diff()
    pos_mf = rmf.where(delta_tp > 0.0, 0.0).rolling(window=period, min_periods=period).sum()
    neg_mf = rmf.where(delta_tp < 0.0, 0.0).rolling(window=period, min_periods=period).sum()
    both_zero = (pos_mf == 0.0) & (neg_mf == 0.0)
    ratio = pos_mf / neg_mf.replace(0.0, np.nan)
    mfi = 100.0 - (100.0 / (1.0 + ratio))
    mfi = mfi.where(~both_zero, 50.0)
    only_pos = (neg_mf == 0.0) & (pos_mf > 0.0)
    mfi = mfi.where(~only_pos, 100.0)
    return mfi.fillna(50.0)


def compute_supertrend(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 10,
    multiplier: float = 3.0,
) -> tuple[pd.Series, pd.Series]:
    """Compute SuperTrend line and direction (+1 bullish, -1 bearish)."""
    atr = compute_atr(high, low, close, period)
    hl2 = (high + low) / 2.0
    upper_basic = hl2 + multiplier * atr
    lower_basic = hl2 - multiplier * atr

    n = len(close)
    final_upper = upper_basic.to_numpy(dtype=float).copy()
    final_lower = lower_basic.to_numpy(dtype=float).copy()
    close_arr = close.to_numpy(dtype=float)
    st_line = np.zeros(n, dtype=float)
    direction = np.ones(n, dtype=int)

    for i in range(1, n):
        if upper_basic.iloc[i] < final_upper[i - 1] or close_arr[i - 1] > final_upper[i - 1]:
            final_upper[i] = upper_basic.iloc[i]
        else:
            final_upper[i] = final_upper[i - 1]

        if lower_basic.iloc[i] > final_lower[i - 1] or close_arr[i - 1] < final_lower[i - 1]:
            final_lower[i] = lower_basic.iloc[i]
        else:
            final_lower[i] = final_lower[i - 1]

        if direction[i - 1] == 1:
            if close_arr[i] < final_lower[i]:
                direction[i] = -1
                st_line[i] = final_upper[i]
            else:
                direction[i] = 1
                st_line[i] = final_lower[i]
        else:
            if close_arr[i] > final_upper[i]:
                direction[i] = 1
                st_line[i] = final_lower[i]
            else:
                direction[i] = -1
                st_line[i] = final_upper[i]

    st_line[0] = final_lower[0]
    return pd.Series(st_line, index=close.index), pd.Series(direction, index=close.index)


def classify_candle_pattern(
    prev_open: float,
    prev_high: float,
    prev_low: float,
    prev_close: float,
    curr_open: float,
    curr_high: float,
    curr_low: float,
    curr_close: float,
) -> str:
    """Identify basic single- or two-bar candlestick price-action patterns."""
    rng = max(curr_high - curr_low, 1e-12)
    body = abs(curr_close - curr_open)
    upper_wick = curr_high - max(curr_open, curr_close)
    lower_wick = min(curr_open, curr_close) - curr_low
    is_bull = curr_close > curr_open
    is_bear = curr_close < curr_open
    prev_bull = prev_close > prev_open
    prev_bear = prev_close < prev_open
    prev_body = abs(prev_close - prev_open)

    if body <= rng * 0.12 and rng > 1e-12:
        if lower_wick >= rng * 0.55 and upper_wick <= rng * 0.25:
            return "BULLISH_PIN"
        if upper_wick >= rng * 0.55 and lower_wick <= rng * 0.25:
            return "BEARISH_PIN"
        return "DOJI"

    if is_bull and prev_bear and curr_open <= prev_close and curr_close >= prev_open and body > prev_body:
        return "BULLISH_ENGULFING"
    if is_bear and prev_bull and curr_open >= prev_close and curr_close <= prev_open and body > prev_body:
        return "BEARISH_ENGULFING"

    if is_bull and lower_wick >= body * 2.0 and upper_wick <= body * 0.6:
        return "BULLISH_PIN"
    if is_bear and upper_wick >= body * 2.0 and lower_wick <= body * 0.6:
        return "BEARISH_PIN"

    if is_bull and (body / rng) >= 0.62:
        return "BULLISH_MOMENTUM"
    if is_bear and (body / rng) >= 0.62:
        return "BEARISH_MOMENTUM"

    return "NEUTRAL"


def enrich_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the full multi-category technical indicator suite to a copy of OHLCV."""
    out = df.copy()
    close = out["close"]
    high = out["high"]
    low = out["low"]

    # Trend Ribbon (20 EMAs + 14 SMAs + SuperTrend)
    for period in (3, 5, 8, 9, 10, 12, 13, 15, 20, 21, 25, 30, 34, 50, 55, 75, 89, 100, 144, 200):
        out[f"ema_{period}"] = compute_ema(close, period)
    for period in (5, 10, 15, 20, 30, 40, 50, 60, 75, 100, 120, 150, 180, 200):
        out[f"sma_{period}"] = compute_sma(close, period)
    st_line, st_dir = compute_supertrend(high, low, close)
    out["supertrend"] = st_line
    out["supertrend_dir"] = st_dir

    # Directional Strength
    adx, plus_di, minus_di = compute_adx(high, low, close, 14)
    out["adx_14"] = adx
    out["plus_di"] = plus_di
    out["minus_di"] = minus_di

    # Multi-period RSI (10 periods) & StochRSI
    for period in (4, 6, 7, 9, 11, 14, 18, 21, 25, 28):
        out[f"rsi_{period}"] = compute_rsi(close, period)
    rsi14 = out["rsi_14"]
    rsi_min = rsi14.rolling(14, min_periods=14).min()
    rsi_max = rsi14.rolling(14, min_periods=14).max()
    stoch_rsi = ((rsi14 - rsi_min) / (rsi_max - rsi_min).replace(0.0, np.nan)) * 100.0
    out["stoch_rsi"] = stoch_rsi.fillna(50.0)

    # Dual MACD
    macd_line, signal_line, macd_hist = compute_macd(close, 12, 26, 9)
    out["macd"] = macd_line
    out["macd_signal"] = signal_line
    out["macd_hist"] = macd_hist

    f_macd, f_sig, f_hist = compute_macd(close, 5, 13, 4)
    out["macd_fast"] = f_macd
    out["macd_fast_signal"] = f_sig
    out["macd_fast_hist"] = f_hist

    # Volatility Channels (Bollinger + Keltner) & ATR
    bb_mid, bb_upper, bb_lower, bb_width_pct = compute_bollinger_bands(close)
    out["bb_mid"] = bb_mid
    out["bb_upper"] = bb_upper
    out["bb_lower"] = bb_lower
    out["bb_width_pct"] = bb_width_pct

    out["atr_14"] = compute_atr(high, low, close, 14)
    out["atr_pct"] = (out["atr_14"] / close.replace(0.0, np.nan) * 100.0).fillna(0.0)
    out["kc_upper"] = out["ema_21"] + 1.5 * out["atr_14"]
    out["kc_lower"] = out["ema_21"] - 1.5 * out["atr_14"]

    # Oscillators
    stoch_k, stoch_d = compute_stochastic(high, low, close)
    out["stoch_k"] = stoch_k
    out["stoch_d"] = stoch_d
    out["cci_20"] = compute_cci(high, low, close, 20)
    for period in (10, 14, 30):
        out[f"cci_{period}"] = compute_cci(high, low, close, period)
    out["williams_r"] = compute_williams_r(high, low, close, 14)
    for period in (7, 21, 28):
        out[f"wr_{period}"] = compute_williams_r(high, low, close, period)
    out["roc_9"] = compute_roc(close, 9)
    for period in (1, 3, 5, 7, 12, 15, 20, 25, 30):
        out[f"roc_{period}"] = compute_roc(close, period)
    out["ao"] = compute_awesome_oscillator(high, low)
    vol = out["volume"] if "volume" in out.columns else pd.Series(0.0, index=out.index)
    out["mfi_14"] = compute_mfi(high, low, close, vol, 14)
    out["swing_high_20"] = high.shift(1).rolling(window=20, min_periods=5).max().bfill()
    out["swing_low_20"] = low.shift(1).rolling(window=20, min_periods=5).min().bfill()

    # Ichimoku Equilibrium (Tenkan-Sen 9 & Kijun-Sen 26)
    out["tenkan_9"] = ((high.rolling(9, min_periods=1).max() + low.rolling(9, min_periods=1).min()) / 2.0)
    out["kijun_26"] = ((high.rolling(26, min_periods=1).max() + low.rolling(26, min_periods=1).min()) / 2.0)

    # Choppiness Index (14) — >61.8 = sideways/ranging, <38.2 = strong trend
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    tr_sum = tr.rolling(14, min_periods=14).sum()
    hh_14 = high.rolling(14, min_periods=14).max()
    ll_14 = low.rolling(14, min_periods=14).min()
    span_14 = (hh_14 - ll_14).replace(0.0, np.nan)
    chop = 100.0 * np.log10((tr_sum / span_14).clip(lower=1e-9)) / np.log10(14.0)
    out["chop_14"] = chop.clip(0.0, 100.0).fillna(50.0)

    return out

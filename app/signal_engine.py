"""Multi-indicator signal scoring engine, HTF sync, chop filter, and historical backtester."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import timedelta
import math
import re
from typing import Any, Dict, List, Optional

import pandas as pd

from app.config import STRATEGY_MODES
from app.indicators import (
    classify_candle_pattern,
    compute_ema,
    compute_rsi,
    compute_supertrend,
    enrich_indicators,
)
from app.market_data import MarketSeries


@dataclass
class IndicatorVote:
    """Single indicator family contribution toward CALL or PUT direction."""

    name: str
    bias: str  # "CALL", "PUT", "NEUTRAL"
    points: float
    detail: str


@dataclass
class BacktestSummary:
    """Historical bar-by-bar verification stats on fetched candles."""

    tested_bars: int
    expiry_candles: int
    signals_found: int
    wins: int
    losses: int
    ties: int
    win_rate_pct: Optional[float]


@dataclass
class SignalAnalysis:
    """Complete scan output for a single pair and timeframe."""

    pair: str
    category: str
    provider: str
    timeframe: str
    strategy_mode: str
    signal: str  # "CALL", "PUT", "WAIT"
    confidence: float
    bull_score: float
    bear_score: float
    entry_price: float
    live_price: float
    decimals: int
    candle_time_utc: str
    latest_time_utc: str
    candle_pattern: str
    is_choppy: bool
    is_stale: bool
    stale_reason: Optional[str]
    suggested_expiry: str
    summary_reason: str
    htf_timeframe: Optional[str]
    htf_bias: Optional[str]
    signal_grade: str
    support_level: float
    resistance_level: float
    indicator_consensus: Dict[str, int]
    target_projection: Optional[Dict[str, Any]]
    votes: List[IndicatorVote]
    metrics: Dict[str, float]
    backtest: BacktestSummary
    recent_candles: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize analysis into JSON-safe primitives."""
        data = asdict(self)
        data["votes"] = [asdict(v) for v in self.votes]
        data["backtest"] = asdict(self.backtest)
        return data


def _compute_htf_bias(htf_series: Optional[MarketSeries]) -> tuple[Optional[str], Optional[str], str]:
    """Evaluate higher-timeframe trend bias on its latest confirmed candle."""
    if htf_series is None or htf_series.is_stale or len(htf_series.df) < 55:
        return (htf_series.timeframe.code if htf_series else None), None, "Higher-timeframe sync unavailable"

    df = htf_series.df
    close_s = df["close"]
    ema_9 = compute_ema(close_s, 9)
    ema_21 = compute_ema(close_s, 21)
    ema_50 = compute_ema(close_s, 50)
    _, st_dir = compute_supertrend(df["high"], df["low"], close_s)
    rsi_14 = compute_rsi(close_s, 14)

    latest_ts = df["timestamp"].iloc[-1].to_pydatetime()
    age_s = (htf_series.fetched_at_utc - latest_ts).total_seconds()
    idx = len(df) - 2 if age_s < htf_series.timeframe.seconds and len(df) >= 62 else len(df) - 1

    close = float(close_s.iloc[idx])
    e9 = float(ema_9.iloc[idx])
    e21 = float(ema_21.iloc[idx])
    e50 = float(ema_50.iloc[idx])
    bull_pts = 0
    bear_pts = 0
    if e9 > e21 > e50 and close > e9:
        bull_pts += 2
    elif e9 < e21 < e50 and close < e9:
        bear_pts += 2

    if int(st_dir.iloc[idx]) == 1:
        bull_pts += 1
    else:
        bear_pts += 1

    r14 = float(rsi_14.iloc[idx])
    if r14 > 52.0:
        bull_pts += 1
    elif r14 < 48.0:
        bear_pts += 1

    if bull_pts >= 3 and bear_pts == 0:
        return htf_series.timeframe.code, "CALL", f"HTF {htf_series.timeframe.code} bullish (EMAs + SuperTrend + RSI)"
    if bear_pts >= 3 and bull_pts == 0:
        return htf_series.timeframe.code, "PUT", f"HTF {htf_series.timeframe.code} bearish (EMAs + SuperTrend + RSI)"
    return htf_series.timeframe.code, "NEUTRAL", f"HTF {htf_series.timeframe.code} mixed/neutral"


def _score_bar(
    df: pd.DataFrame,
    idx: int,
    mode_cfg: Dict[str, float],
    mode_name: str = "balanced",
    cols: Optional[Dict[str, Any]] = None,
    collect_votes: bool = True,
) -> Dict[str, Any]:
    """Compute multi-category directional scores, individual indicator consensus, and chop state."""
    c = cols if cols is not None else {col: df[col].to_numpy() for col in df.columns}
    prev_idx = idx - 1

    close = float(c["close"][idx])
    ema_periods = (5, 9, 13, 21, 34, 50, 100, 200)
    ema_9 = float(c["ema_9"][idx])
    ema_21 = float(c["ema_21"][idx])
    ema_50 = float(c["ema_50"][idx])
    sma_20 = float(c["sma_20"][idx])
    sma_50 = float(c["sma_50"][idx])
    st_dir = int(c["supertrend_dir"][idx])

    adx = float(c["adx_14"][idx])
    plus_di = float(c["plus_di"][idx])
    minus_di = float(c["minus_di"][idx])

    rsi_7 = float(c["rsi_7"][idx])
    rsi_14 = float(c["rsi_14"][idx])
    rsi_21 = float(c["rsi_21"][idx])
    prev_rsi = float(c["rsi_14"][prev_idx])

    macd = float(c["macd"][idx])
    macd_signal = float(c["macd_signal"][idx])
    macd_hist = float(c["macd_hist"][idx])
    prev_macd = float(c["macd"][prev_idx])
    prev_macd_signal = float(c["macd_signal"][prev_idx])
    prev_macd_hist = float(c["macd_hist"][prev_idx])

    f_macd = float(c["macd_fast"][idx])
    f_sig = float(c["macd_fast_signal"][idx])

    stoch_k = float(c["stoch_k"][idx])
    stoch_d = float(c["stoch_d"][idx])
    prev_stoch_k = float(c["stoch_k"][prev_idx])
    prev_stoch_d = float(c["stoch_d"][prev_idx])
    stoch_rsi = float(c["stoch_rsi"][idx])

    cci = float(c["cci_20"][idx])
    will_r = float(c["williams_r"][idx])
    roc = float(c["roc_9"][idx])
    ao = float(c["ao"][idx])
    prev_ao = float(c["ao"][prev_idx])

    bb_upper = float(c["bb_upper"][idx])
    bb_mid = float(c["bb_mid"][idx])
    bb_lower = float(c["bb_lower"][idx])
    bb_width_pct = float(c["bb_width_pct"][idx])
    kc_upper = float(c["kc_upper"][idx])
    kc_lower = float(c["kc_lower"][idx])

    bull = 0.0
    bear = 0.0
    votes: List[IndicatorVote] = []
    ind_calls = 0
    ind_puts = 0
    ind_neutrals = 0

    def _tally(bias: str) -> None:
        nonlocal ind_calls, ind_puts, ind_neutrals
        if bias == "CALL":
            ind_calls += 1
        elif bias == "PUT":
            ind_puts += 1
        else:
            ind_neutrals += 1

    # Individual EMA signals (8 EMAs)
    ema_above = 0
    for p in ema_periods:
        ev = float(c[f"ema_{p}"][idx])
        if close > ev:
            ema_above += 1
            _tally("CALL")
        elif close < ev:
            _tally("PUT")
        else:
            _tally("NEUTRAL")

    # 1. EMA Ribbon Stack (max 16)
    if ema_9 > ema_21 > ema_50 and ema_above >= 6:
        bull += 16.0
        votes.append(IndicatorVote("EMA Ribbon (8 EMAs)", "CALL", 16.0, f"Bullish stack ({ema_above}/8 EMAs below price)"))
    elif ema_9 > ema_21 and ema_above >= 5:
        bull += 10.0
        votes.append(IndicatorVote("EMA Ribbon (8 EMAs)", "CALL", 10.0, f"Short-term bullish ({ema_above}/8 EMAs below price)"))
    elif ema_9 < ema_21 < ema_50 and ema_above <= 2:
        bear += 16.0
        votes.append(IndicatorVote("EMA Ribbon (8 EMAs)", "PUT", 16.0, f"Bearish stack ({8 - ema_above}/8 EMAs above price)"))
    elif ema_9 < ema_21 and ema_above <= 3:
        bear += 10.0
        votes.append(IndicatorVote("EMA Ribbon (8 EMAs)", "PUT", 10.0, f"Short-term bearish ({8 - ema_above}/8 EMAs above price)"))
    else:
        votes.append(IndicatorVote("EMA Ribbon (8 EMAs)", "NEUTRAL", 0.0, f"Mixed ribbon ({ema_above}/8 bullish)"))

    # 2. SMA (20/50) & SuperTrend (10,3) (3 indicators, max 12)
    _tally("CALL" if close > sma_20 else ("PUT" if close < sma_20 else "NEUTRAL"))
    _tally("CALL" if close > sma_50 else ("PUT" if close < sma_50 else "NEUTRAL"))
    _tally("CALL" if st_dir == 1 else "PUT")
    if st_dir == 1 and close > sma_20 and sma_20 >= sma_50:
        bull += 12.0
        votes.append(IndicatorVote("SuperTrend & SMAs", "CALL", 12.0, "SuperTrend bullish + price above SMA 20/50"))
    elif st_dir == 1 and close > sma_20:
        bull += 7.0
        votes.append(IndicatorVote("SuperTrend & SMAs", "CALL", 7.0, "SuperTrend bullish & above SMA 20"))
    elif st_dir == -1 and close < sma_20 and sma_20 <= sma_50:
        bear += 12.0
        votes.append(IndicatorVote("SuperTrend & SMAs", "PUT", 12.0, "SuperTrend bearish + price below SMA 20/50"))
    elif st_dir == -1 and close < sma_20:
        bear += 7.0
        votes.append(IndicatorVote("SuperTrend & SMAs", "PUT", 7.0, "SuperTrend bearish & below SMA 20"))
    else:
        votes.append(IndicatorVote("SuperTrend & SMAs", "NEUTRAL", 0.0, "SuperTrend & SMAs conflicted"))

    # 3. ADX (14) & +DI/-DI (2 indicators, max 12)
    _tally("CALL" if (adx >= 16.0 and plus_di > minus_di) else ("PUT" if (adx >= 16.0 and minus_di > plus_di) else "NEUTRAL"))
    _tally("CALL" if plus_di > minus_di else ("PUT" if minus_di > plus_di else "NEUTRAL"))
    if adx >= 22.0 and plus_di > minus_di:
        bull += 12.0
        votes.append(IndicatorVote("ADX & +DI/-DI", "CALL", 12.0, f"Strong uptrend (ADX {adx:.1f}, +DI {plus_di:.1f} > -DI {minus_di:.1f})"))
    elif adx >= 16.0 and plus_di > minus_di:
        bull += 6.0
        votes.append(IndicatorVote("ADX & +DI/-DI", "CALL", 6.0, f"Moderate uptrend (ADX {adx:.1f}, +DI > -DI)"))
    elif adx >= 22.0 and minus_di > plus_di:
        bear += 12.0
        votes.append(IndicatorVote("ADX & +DI/-DI", "PUT", 12.0, f"Strong downtrend (ADX {adx:.1f}, -DI {minus_di:.1f} > +DI {plus_di:.1f})"))
    elif adx >= 16.0 and minus_di > plus_di:
        bear += 6.0
        votes.append(IndicatorVote("ADX & +DI/-DI", "PUT", 6.0, f"Moderate downtrend (ADX {adx:.1f}, -DI > +DI)"))
    else:
        votes.append(IndicatorVote("ADX & +DI/-DI", "NEUTRAL", 0.0, f"Weak trend strength (ADX {adx:.1f})"))

    # 4. Multi-Period RSI (7/14/21) (3 indicators, max 14)
    for r_val in (rsi_7, rsi_14, rsi_21):
        if 52.0 <= r_val <= 68.0:
            _tally("CALL")
        elif 32.0 <= r_val <= 48.0:
            _tally("PUT")
        else:
            _tally("NEUTRAL")
    if 50.0 < rsi_14 <= 64.0 and rsi_14 >= prev_rsi and rsi_7 > 50.0:
        bull += 12.0
        votes.append(IndicatorVote("RSI Trio (7/14/21)", "CALL", 12.0, f"Healthy bullish RSI ({rsi_7:.1f}/{rsi_14:.1f}/{rsi_21:.1f})"))
    elif rsi_14 <= 38.0 and rsi_14 > prev_rsi and rsi_7 > float(c["rsi_7"][prev_idx]):
        bull += 14.0
        votes.append(IndicatorVote("RSI Trio (7/14/21)", "CALL", 14.0, f"Oversold RSI bounce ({rsi_14:.1f} turning up)"))
    elif 36.0 <= rsi_14 < 50.0 and rsi_14 <= prev_rsi and rsi_7 < 50.0:
        bear += 12.0
        votes.append(IndicatorVote("RSI Trio (7/14/21)", "PUT", 12.0, f"Healthy bearish RSI ({rsi_7:.1f}/{rsi_14:.1f}/{rsi_21:.1f})"))
    elif rsi_14 >= 62.0 and rsi_14 < prev_rsi and rsi_7 < float(c["rsi_7"][prev_idx]):
        bear += 14.0
        votes.append(IndicatorVote("RSI Trio (7/14/21)", "PUT", 14.0, f"Overbought RSI rejection ({rsi_14:.1f} turning down)"))
    elif rsi_14 > 69.0:
        bull = max(0.0, bull - 14.0)
        votes.append(IndicatorVote("RSI Trio (7/14/21)", "NEUTRAL", -14.0, f"Overbought anti-chase guard (RSI {rsi_14:.1f})"))
    elif rsi_14 < 31.0:
        bear = max(0.0, bear - 14.0)
        votes.append(IndicatorVote("RSI Trio (7/14/21)", "NEUTRAL", -14.0, f"Oversold anti-chase guard (RSI {rsi_14:.1f})"))
    else:
        votes.append(IndicatorVote("RSI Trio (7/14/21)", "NEUTRAL", 0.0, f"RSI neutral ({rsi_7:.1f}/{rsi_14:.1f}/{rsi_21:.1f})"))

    # 5. Dual MACD (12/26/9 & Fast 5/13/4) (2 indicators, max 12)
    _tally("CALL" if macd > macd_signal else ("PUT" if macd < macd_signal else "NEUTRAL"))
    _tally("CALL" if f_macd > f_sig else ("PUT" if f_macd < f_sig else "NEUTRAL"))
    bull_macd_cross = prev_macd <= prev_macd_signal and macd > macd_signal
    bear_macd_cross = prev_macd >= prev_macd_signal and macd < macd_signal
    if bull_macd_cross or (macd > macd_signal and macd_hist > prev_macd_hist and f_macd > f_sig):
        bull += 12.0
        votes.append(IndicatorVote("Dual MACD (12/26 & 5/13)", "CALL", 12.0, "Standard & Fast MACD bullish momentum"))
    elif macd > macd_signal and macd_hist > prev_macd_hist:
        bull += 8.0
        votes.append(IndicatorVote("Dual MACD (12/26 & 5/13)", "CALL", 8.0, "Standard MACD histogram rising"))
    elif bear_macd_cross or (macd < macd_signal and macd_hist < prev_macd_hist and f_macd < f_sig):
        bear += 12.0
        votes.append(IndicatorVote("Dual MACD (12/26 & 5/13)", "PUT", 12.0, "Standard & Fast MACD bearish momentum"))
    elif macd < macd_signal and macd_hist < prev_macd_hist:
        bear += 8.0
        votes.append(IndicatorVote("Dual MACD (12/26 & 5/13)", "PUT", 8.0, "Standard MACD histogram falling"))
    else:
        votes.append(IndicatorVote("Dual MACD (12/26 & 5/13)", "NEUTRAL", 0.0, "MACD momentum flattening"))

    # 6. Stochastic (14,3,3) & StochRSI (2 indicators, max 10)
    _tally("CALL" if (stoch_k > stoch_d and stoch_k < 80.0) else ("PUT" if (stoch_k < stoch_d and stoch_k > 20.0) else "NEUTRAL"))
    _tally("CALL" if (50.0 < stoch_rsi < 85.0) else ("PUT" if (15.0 < stoch_rsi < 50.0) else "NEUTRAL"))
    bull_stoch_cross = prev_stoch_k <= prev_stoch_d and stoch_k > stoch_d
    bear_stoch_cross = prev_stoch_k >= prev_stoch_d and stoch_k < stoch_d
    if (bull_stoch_cross and stoch_k < 75.0) or (stoch_k > stoch_d and stoch_k < 70.0 and stoch_k > prev_stoch_k):
        pts = 10.0 if (bull_stoch_cross or stoch_k <= 38.0) else 7.0
        bull += pts
        votes.append(IndicatorVote("Stochastic & StochRSI", "CALL", pts, f"%K {stoch_k:.1f} > %D {stoch_d:.1f}, StochRSI {stoch_rsi:.0f}"))
    elif (bear_stoch_cross and stoch_k > 25.0) or (stoch_k < stoch_d and stoch_k > 30.0 and stoch_k < prev_stoch_k):
        pts = 10.0 if (bear_stoch_cross or stoch_k >= 62.0) else 7.0
        bear += pts
        votes.append(IndicatorVote("Stochastic & StochRSI", "PUT", pts, f"%K {stoch_k:.1f} < %D {stoch_d:.1f}, StochRSI {stoch_rsi:.0f}"))
    else:
        votes.append(IndicatorVote("Stochastic & StochRSI", "NEUTRAL", 0.0, f"%K {stoch_k:.1f} / %D {stoch_d:.1f} neutral"))

    # 7. Oscillator Consensus: CCI(20), Williams %R(14), ROC(9), Awesome Oscillator (4 indicators, max 10)
    osc_bull = 0
    osc_bear = 0
    for cond_b, cond_p in (
        (cci > 50.0, cci < -50.0),
        (-50.0 < will_r < -15.0, -85.0 < will_r < -50.0),
        (roc > 0.0, roc < 0.0),
        (ao > 0.0 and ao >= prev_ao, ao < 0.0 and ao <= prev_ao),
    ):
        if cond_b:
            osc_bull += 1
            _tally("CALL")
        elif cond_p:
            osc_bear += 1
            _tally("PUT")
        else:
            _tally("NEUTRAL")

    if osc_bull >= 3 and osc_bear == 0:
        bull += 10.0
        votes.append(IndicatorVote("Oscillators (CCI/WR/ROC/AO)", "CALL", 10.0, f"{osc_bull}/4 oscillators bullish (CCI {cci:.0f}, WR {will_r:.0f})"))
    elif osc_bull >= 2 and osc_bear == 0:
        bull += 6.0
        votes.append(IndicatorVote("Oscillators (CCI/WR/ROC/AO)", "CALL", 6.0, f"{osc_bull}/4 oscillators bullish"))
    elif osc_bear >= 3 and osc_bull == 0:
        bear += 10.0
        votes.append(IndicatorVote("Oscillators (CCI/WR/ROC/AO)", "PUT", 10.0, f"{osc_bear}/4 oscillators bearish (CCI {cci:.0f}, WR {will_r:.0f})"))
    elif osc_bear >= 2 and osc_bull == 0:
        bear += 6.0
        votes.append(IndicatorVote("Oscillators (CCI/WR/ROC/AO)", "PUT", 6.0, f"{osc_bear}/4 oscillators bearish"))
    else:
        votes.append(IndicatorVote("Oscillators (CCI/WR/ROC/AO)", "NEUTRAL", 0.0, f"Mixed oscillators ({osc_bull} bull / {osc_bear} bear)"))

    # 8. Volatility Channels & Mean-Reversion Band Bounce (Bollinger 20/2 & Keltner 20/1.5)
    bb_bias = "NEUTRAL"
    kc_bias = "NEUTRAL"
    mr_bull_bounce = (
        pd.notna(bb_lower)
        and adx < 36.0
        and (float(c["low"][idx]) <= bb_lower or float(c["low"][prev_idx]) <= float(c["bb_lower"][prev_idx]))
        and close > float(c["open"][idx])
        and rsi_14 < 44.0
        and (cci < -80.0 or will_r < -70.0)
        and stoch_k >= prev_stoch_k
    )
    mr_bear_bounce = (
        pd.notna(bb_upper)
        and adx < 36.0
        and (float(c["high"][idx]) >= bb_upper or float(c["high"][prev_idx]) >= float(c["bb_upper"][prev_idx]))
        and close < float(c["open"][idx])
        and rsi_14 > 56.0
        and (cci > 80.0 or will_r > -30.0)
        and stoch_k <= prev_stoch_k
    )
    if pd.notna(bb_mid) and pd.notna(bb_lower) and pd.notna(bb_upper):
        if mr_bull_bounce or (bb_mid < close < bb_upper):
            bb_bias = "CALL"
        elif mr_bear_bounce or (bb_lower < close < bb_mid):
            bb_bias = "PUT"
    if ema_21 < close < kc_upper:
        kc_bias = "CALL"
    elif kc_lower < close < ema_21:
        kc_bias = "PUT"
    _tally(bb_bias)
    _tally(kc_bias)

    if mr_bull_bounce:
        # High-probability oversold Bollinger rejection setup overrides stale bearish momentum.
        bull += 78.0 if mode_name == "reversion" else 54.0
        bear = min(bear, 10.0) if mode_name == "reversion" else max(0.0, bear * 0.30)
        votes.append(IndicatorVote("Bollinger Band Reversal", "CALL", 78.0 if mode_name == "reversion" else 54.0, f"Oversold BB bounce (RSI {rsi_14:.1f}, CCI {cci:.0f}, Stoch turning up)"))
    elif mr_bear_bounce:
        bear += 78.0 if mode_name == "reversion" else 54.0
        bull = min(bull, 10.0) if mode_name == "reversion" else max(0.0, bull * 0.30)
        votes.append(IndicatorVote("Bollinger Band Reversal", "PUT", 78.0 if mode_name == "reversion" else 54.0, f"Overbought BB rejection (RSI {rsi_14:.1f}, CCI {cci:.0f}, Stoch turning down)"))
    elif pd.notna(bb_upper) and close >= bb_upper:
        bull = max(0.0, bull - 14.0)
        votes.append(IndicatorVote("Bollinger & Keltner", "NEUTRAL", -14.0, "Price stretched above upper BB (anti-chase guard)"))
    elif pd.notna(bb_lower) and close <= bb_lower:
        bear = max(0.0, bear - 14.0)
        votes.append(IndicatorVote("Bollinger & Keltner", "NEUTRAL", -14.0, "Price stretched below lower BB (anti-chase guard)"))
    elif bb_bias == "CALL" and kc_bias == "CALL":
        bull += 8.0
        votes.append(IndicatorVote("Bollinger & Keltner", "CALL", 8.0, "Bullish zone inside BB & Keltner channels"))
    elif bb_bias == "PUT" and kc_bias == "PUT":
        bear += 8.0
        votes.append(IndicatorVote("Bollinger & Keltner", "PUT", 8.0, "Bearish zone inside BB & Keltner channels"))
    elif bb_bias == "CALL" or kc_bias == "CALL":
        bull += 4.0
        votes.append(IndicatorVote("Bollinger & Keltner", "CALL", 4.0, "Partial bullish channel alignment"))
    elif bb_bias == "PUT" or kc_bias == "PUT":
        bear += 4.0
        votes.append(IndicatorVote("Bollinger & Keltner", "PUT", 4.0, "Partial bearish channel alignment"))
    else:
        votes.append(IndicatorVote("Bollinger & Keltner", "NEUTRAL", 0.0, "Price in neutral channel zone"))

    # 9. Candlestick Price Action (1 signal, max 8)
    pattern = classify_candle_pattern(
        float(c["open"][prev_idx]),
        float(c["high"][prev_idx]),
        float(c["low"][prev_idx]),
        float(c["close"][prev_idx]),
        float(c["open"][idx]),
        float(c["high"][idx]),
        float(c["low"][idx]),
        close,
    )
    if pattern in ("BULLISH_ENGULFING", "BULLISH_PIN", "BULLISH_MOMENTUM"):
        bull += 8.0
        _tally("CALL")
        votes.append(IndicatorVote("Price Action", "CALL", 8.0, f"Candle pattern: {pattern}"))
    elif pattern in ("BEARISH_ENGULFING", "BEARISH_PIN", "BEARISH_MOMENTUM"):
        bear += 8.0
        _tally("PUT")
        votes.append(IndicatorVote("Price Action", "PUT", 8.0, f"Candle pattern: {pattern}"))
    else:
        _tally("NEUTRAL")
        votes.append(IndicatorVote("Price Action", "NEUTRAL", 0.0, f"Candle pattern: {pattern}"))

    # 10. Volume Flow (MFI 14 when exchange volume exists) & S/R + News-Spike Volatility Guards
    mfi = float(c["mfi_14"][idx]) if "mfi_14" in c else 50.0
    has_volume = "volume" in c and float(c["volume"][idx]) > 0.0
    if has_volume:
        if 55.0 <= mfi <= 82.0:
            bull += 5.0
            _tally("CALL")
            votes.append(IndicatorVote("Volume Money Flow (MFI)", "CALL", 5.0, f"Buying volume flow (MFI {mfi:.1f})"))
        elif 18.0 <= mfi <= 45.0:
            bear += 5.0
            _tally("PUT")
            votes.append(IndicatorVote("Volume Money Flow (MFI)", "PUT", 5.0, f"Selling volume flow (MFI {mfi:.1f})"))
        else:
            _tally("NEUTRAL")
            votes.append(IndicatorVote("Volume Money Flow (MFI)", "NEUTRAL", 0.0, f"Volume flow neutral (MFI {mfi:.1f})"))

    atr = float(c["atr_14"][idx]) if "atr_14" in c else 0.0
    bar_range = float(c["high"][idx]) - float(c["low"][idx])
    if atr > 0.0 and bar_range > 2.6 * atr:
        bull = max(0.0, bull - 18.0)
        bear = max(0.0, bear - 18.0)
        votes.append(IndicatorVote("Volatility Spike Guard", "NEUTRAL", -18.0, "Abnormal news/spike candle (>2.6x ATR)"))

    if atr > 0.0 and mode_name != "reversion" and "swing_high_20" in c:
        sh = float(c["swing_high_20"][idx])
        sl = float(c["swing_low_20"][idx])
        if bull > bear and (sh - close) < 0.25 * atr and close < sh:
            bull = max(0.0, bull - 14.0)
            votes.append(IndicatorVote("S/R Proximity Guard", "NEUTRAL", -14.0, f"Close right below 20-bar resistance ({sh:.5g})"))
        elif bear > bull and (close - sl) < 0.25 * atr and close > sl:
            bear = max(0.0, bear - 14.0)
            votes.append(IndicatorVote("S/R Proximity Guard", "NEUTRAL", -14.0, f"Close right above 20-bar support ({sl:.5g})"))

    # 11. Anti-Chase Trend Pullback Guard: avoid firing trend continuation right after 3+ consecutive same-side bars
    if idx >= 3 and not mr_bull_bounce and not mr_bear_bounce:
        c0 = float(c["close"][idx]) > float(c["open"][idx])
        c1 = float(c["close"][idx - 1]) > float(c["open"][idx - 1])
        c2 = float(c["close"][idx - 2]) > float(c["open"][idx - 2])
        if c0 and c1 and c2 and bull > bear:
            bull = max(0.0, bull - 16.0)
            votes.append(IndicatorVote("Exhaustion Guard", "NEUTRAL", -16.0, "3 consecutive green bars (pullback risk)"))
        elif (not c0) and (not c1) and (not c2) and bear > bull:
            bear = max(0.0, bear - 16.0)
            votes.append(IndicatorVote("Exhaustion Guard", "NEUTRAL", -16.0, "3 consecutive red bars (bounce risk)"))

    if mode_name == "reversion" and not mr_bull_bounce and not mr_bear_bounce:
        # In pure reversion mode, filter out mid-range trend noise so only extreme band setups fire.
        bull = min(bull, 45.0)
        bear = min(bear, 45.0)

    # 11b. Williams Fractal + Bollinger Band Merge (non-lookahead 5-bar fractal at idx-2)
    if idx >= 4:
        f_idx = idx - 2
        h_arr = c["high"]
        l_arr = c["low"]
        up_frac = (
            float(h_arr[f_idx]) > float(h_arr[f_idx - 1])
            and float(h_arr[f_idx]) > float(h_arr[f_idx - 2])
            and float(h_arr[f_idx]) > float(h_arr[f_idx + 1])
            and float(h_arr[f_idx]) > float(h_arr[f_idx + 2])
        )
        dn_frac = (
            float(l_arr[f_idx]) < float(l_arr[f_idx - 1])
            and float(l_arr[f_idx]) < float(l_arr[f_idx - 2])
            and float(l_arr[f_idx]) < float(l_arr[f_idx + 1])
            and float(l_arr[f_idx]) < float(l_arr[f_idx + 2])
        )
        f_bb_u = float(c["bb_upper"][f_idx])
        f_bb_l = float(c["bb_lower"][f_idx])
        if dn_frac and pd.notna(f_bb_l) and float(l_arr[f_idx]) <= f_bb_l:
            wt = 32.0 if mode_name == "bb_fractal" else 10.0
            bull += wt
            _tally("CALL")
            votes.append(IndicatorVote("BB + Williams Fractal", "CALL", wt, "Lower BB + Bullish Fractal merge"))
        elif up_frac and pd.notna(f_bb_u) and float(h_arr[f_idx]) >= f_bb_u:
            wt = 32.0 if mode_name == "bb_fractal" else 10.0
            bear += wt
            _tally("PUT")
            votes.append(IndicatorVote("BB + Williams Fractal", "PUT", wt, "Upper BB + Bearish Fractal merge"))

    # 12. Ichimoku (Tenkan/Kijun) + Double-Band (BB+KC) + Choppiness Regime Confirmation (30+ checks)
    tenkan = float(c["tenkan_9"][idx]) if "tenkan_9" in c else close
    kijun = float(c["kijun_26"][idx]) if "kijun_26" in c else close
    chop = float(c["chop_14"][idx]) if "chop_14" in c else 50.0

    if close > tenkan > kijun:
        bull += 6.0
        _tally("CALL")
        votes.append(IndicatorVote("Ichimoku (Tenkan/Kijun)", "CALL", 6.0, f"Price > Tenkan ({tenkan:.5g}) > Kijun ({kijun:.5g})"))
    elif close < tenkan < kijun:
        bear += 6.0
        _tally("PUT")
        votes.append(IndicatorVote("Ichimoku (Tenkan/Kijun)", "PUT", 6.0, f"Price < Tenkan ({tenkan:.5g}) < Kijun ({kijun:.5g})"))
    else:
        _tally("NEUTRAL")
        votes.append(IndicatorVote("Ichimoku (Tenkan/Kijun)", "NEUTRAL", 0.0, "Ichimoku equilibrium neutral"))

    kc_lower = float(c["kc_lower"][idx]) if "kc_lower" in c else bb_lower
    kc_upper = float(c["kc_upper"][idx]) if "kc_upper" in c else bb_upper
    if mr_bull_bounce and pd.notna(kc_lower) and float(c["low"][idx]) <= kc_lower:
        bull += 8.0
        _tally("CALL")
        votes.append(IndicatorVote("BB + Keltner Double Extreme", "CALL", 8.0, "Pierced both Lower BB & Keltner Channel (strong bounce zone)"))
    elif mr_bear_bounce and pd.notna(kc_upper) and float(c["high"][idx]) >= kc_upper:
        bear += 8.0
        _tally("PUT")
        votes.append(IndicatorVote("BB + Keltner Double Extreme", "PUT", 8.0, "Pierced both Upper BB & Keltner Channel (strong rejection zone)"))
    else:
        _tally("NEUTRAL")

    if chop >= 61.8 and not mr_bull_bounce and not mr_bear_bounce:
        _tally("NEUTRAL")
        if mode_name != "reversion":
            bull = max(0.0, bull - 8.0)
            bear = max(0.0, bear - 8.0)
            votes.append(IndicatorVote("Choppiness Index (14)", "NEUTRAL", -8.0, f"Sideways chop regime (CHOP {chop:.1f} >= 61.8) — trend dampened"))
    elif chop <= 38.2 and adx >= 20.0:
        if bull > bear:
            bull += 5.0
            _tally("CALL")
            votes.append(IndicatorVote("Choppiness Index (14)", "CALL", 5.0, f"Clean trending regime (CHOP {chop:.1f} <= 38.2)"))
        elif bear > bull:
            bear += 5.0
            _tally("PUT")
            votes.append(IndicatorVote("Choppiness Index (14)", "PUT", 5.0, f"Clean trending regime (CHOP {chop:.1f} <= 38.2)"))
        else:
            _tally("NEUTRAL")
    else:
        _tally("NEUTRAL")

    # 13. 100+ Multi-Period Vectorized Consensus Sweep (EMAs, SMAs, RSIs, ROCs, CCIs, WRs)
    sweep_bull = 0
    sweep_bear = 0
    for p in (3, 5, 8, 9, 10, 12, 13, 15, 20, 21, 25, 30, 34, 50, 55, 75, 89, 100, 144, 200):
        col = f"ema_{p}"
        if col in c:
            v = float(c[col][idx])
            if close > v:
                sweep_bull += 1
                _tally("CALL")
            elif close < v:
                sweep_bear += 1
                _tally("PUT")
            else:
                _tally("NEUTRAL")
    for p in (5, 10, 15, 20, 30, 40, 50, 60, 75, 100, 120, 150, 180, 200):
        col = f"sma_{p}"
        if col in c:
            v = float(c[col][idx])
            if close > v:
                sweep_bull += 1
                _tally("CALL")
            elif close < v:
                sweep_bear += 1
                _tally("PUT")
            else:
                _tally("NEUTRAL")
    for p in (4, 6, 7, 9, 11, 14, 18, 21, 25, 28):
        col = f"rsi_{p}"
        if col in c:
            v = float(c[col][idx])
            if 52.0 <= v <= 72.0:
                sweep_bull += 1
                _tally("CALL")
            elif 28.0 <= v <= 48.0:
                sweep_bear += 1
                _tally("PUT")
            else:
                _tally("NEUTRAL")
    for p in (1, 3, 5, 7, 9, 12, 15, 20, 25, 30):
        col = f"roc_{p}"
        if col in c:
            v = float(c[col][idx])
            if v > 0.0:
                sweep_bull += 1
                _tally("CALL")
            elif v < 0.0:
                sweep_bear += 1
                _tally("PUT")
            else:
                _tally("NEUTRAL")
    for p in (10, 14, 20, 30):
        col = f"cci_{p}"
        if col in c:
            v = float(c[col][idx])
            if 20.0 < v < 180.0:
                sweep_bull += 1
                _tally("CALL")
            elif -180.0 < v < -20.0:
                sweep_bear += 1
                _tally("PUT")
            else:
                _tally("NEUTRAL")
    for col in ("wr_7", "williams_r", "wr_21", "wr_28"):
        if col in c:
            v = float(c[col][idx])
            if -50.0 < v < -15.0:
                sweep_bull += 1
                _tally("CALL")
            elif -85.0 < v < -50.0:
                sweep_bear += 1
                _tally("PUT")
            else:
                _tally("NEUTRAL")
    for fast_p, slow_p in ((3, 8), (5, 13), (8, 21), (9, 21), (12, 25), (15, 30), (20, 50), (34, 89), (50, 100), (100, 200)):
        fc, sc = f"ema_{fast_p}", f"ema_{slow_p}"
        if fc in c and sc in c:
            if float(c[fc][idx]) > float(c[sc][idx]):
                sweep_bull += 1
                _tally("CALL")
            elif float(c[fc][idx]) < float(c[sc][idx]):
                sweep_bear += 1
                _tally("PUT")
            else:
                _tally("NEUTRAL")

    if sweep_bull >= 46 and sweep_bull > sweep_bear * 1.5:
        bull += 4.0
        votes.append(IndicatorVote("100+ Multi-Period Sweep", "CALL", 4.0, f"{sweep_bull} bullish vs {sweep_bear} bearish across 100+ checks"))
    elif sweep_bear >= 46 and sweep_bear > sweep_bull * 1.5:
        bear += 4.0
        votes.append(IndicatorVote("100+ Multi-Period Sweep", "PUT", 4.0, f"{sweep_bear} bearish vs {sweep_bull} bullish across 100+ checks"))
    else:
        votes.append(IndicatorVote("100+ Multi-Period Sweep", "NEUTRAL", 0.0, f"Sweep split ({sweep_bull} bull / {sweep_bear} bear)"))

    # 14. Smart Money Concepts (SMC): Non-lookahead Swing Structure (BOS) & Fair Value Gap (FVG)
    if idx >= 12:
        h_arr = c["high"]
        l_arr = c["low"]
        # Confirmed non-lookahead 3-bar pivot highs/lows in recent window
        swing_hi_vals = []
        swing_lo_vals = []
        for k in range(max(3, idx - 25), idx - 2):
            if (
                float(h_arr[k]) > float(h_arr[k - 1])
                and float(h_arr[k]) > float(h_arr[k - 2])
                and float(h_arr[k]) > float(h_arr[k + 1])
                and float(h_arr[k]) > float(h_arr[k + 2])
            ):
                swing_hi_vals.append(float(h_arr[k]))
            if (
                float(l_arr[k]) < float(l_arr[k - 1])
                and float(l_arr[k]) < float(l_arr[k - 2])
                and float(l_arr[k]) < float(l_arr[k + 1])
                and float(l_arr[k]) < float(l_arr[k + 2])
            ):
                swing_lo_vals.append(float(l_arr[k]))

        smc_bull = False
        smc_bear = False
        if len(swing_hi_vals) >= 2 and len(swing_lo_vals) >= 2:
            if swing_hi_vals[-1] > swing_hi_vals[-2] and swing_lo_vals[-1] > swing_lo_vals[-2]:
                smc_bull = True
            elif swing_hi_vals[-1] < swing_hi_vals[-2] and swing_lo_vals[-1] < swing_lo_vals[-2]:
                smc_bear = True

        # Fair Value Gap (3-bar imbalance)
        fvg_bull = float(l_arr[idx]) > float(h_arr[idx - 2])
        fvg_bear = float(h_arr[idx]) < float(l_arr[idx - 2])

        if smc_bull and (fvg_bull or close > swing_hi_vals[-1]):
            bull += 8.0
            _tally("CALL")
            votes.append(IndicatorVote("SMC (BOS + FVG)", "CALL", 8.0, "Bullish Break of Structure (HH/HL) + FVG"))
        elif smc_bear and (fvg_bear or close < swing_lo_vals[-1]):
            bear += 8.0
            _tally("PUT")
            votes.append(IndicatorVote("SMC (BOS + FVG)", "PUT", 8.0, "Bearish Break of Structure (LH/LL) + FVG"))
        elif smc_bull:
            bull += 4.0
            _tally("CALL")
            votes.append(IndicatorVote("SMC (Market Structure)", "CALL", 4.0, "Bullish HH/HL structure"))
        elif smc_bear:
            bear += 4.0
            _tally("PUT")
            votes.append(IndicatorVote("SMC (Market Structure)", "PUT", 4.0, "Bearish LH/LL structure"))
        else:
            _tally("NEUTRAL")
            votes.append(IndicatorVote("SMC (Market Structure)", "NEUTRAL", 0.0, "SMC structure neutral"))

    bull = min(100.0, bull)
    bear = min(100.0, bear)
    is_choppy = bb_width_pct < mode_cfg["min_bb_width_pct"]
    dominant = max(bull, bear)
    opposite = min(bull, bear)
    confidence = round(max(0.0, min(99.0, dominant * 0.8 + (dominant - opposite) * 0.3)), 1)

    signal = "WAIT"
    if not is_choppy and (dominant - opposite) >= mode_cfg["min_margin"] and confidence >= mode_cfg["min_confidence"]:
        signal = "CALL" if bull > bear else "PUT"

    return {
        "signal": signal,
        "confidence": confidence,
        "bull_score": round(bull, 1),
        "bear_score": round(bear, 1),
        "is_choppy": is_choppy,
        "candle_pattern": pattern,
        "votes": votes,
        "indicator_consensus": {
            "total_checked": ind_calls + ind_puts + ind_neutrals,
            "call_votes": ind_calls,
            "put_votes": ind_puts,
            "neutral_votes": ind_neutrals,
        },
    }


def run_backtest(
    enriched_df: pd.DataFrame,
    mode_cfg: Dict[str, float],
    expiry_candles: int = 1,
    end_idx: Optional[int] = None,
    mode_name: str = "balanced",
    cols: Optional[Dict[str, Any]] = None,
) -> BacktestSummary:
    """Evaluate historical signal accuracy over completed bars without lookahead bias."""
    limit_idx = end_idx if end_idx is not None else len(enriched_df) - 1
    start_idx = max(55, limit_idx - 150)
    last_entry_idx = limit_idx - expiry_candles

    if last_entry_idx <= start_idx:
        return BacktestSummary(0, expiry_candles, 0, 0, 0, 0, None)

    c = cols if cols is not None else {col: enriched_df[col].to_numpy() for col in enriched_df.columns}
    close_arr = c["close"]

    wins = 0
    losses = 0
    ties = 0
    signals_found = 0
    tested_bars = last_entry_idx - start_idx + 1

    for idx in range(start_idx, last_entry_idx + 1):
        res = _score_bar(enriched_df, idx, mode_cfg, mode_name=mode_name, cols=c, collect_votes=False)
        sig = res["signal"]
        if sig == "WAIT":
            continue
        signals_found += 1
        entry = float(close_arr[idx])
        exit_price = float(close_arr[idx + expiry_candles])
        if exit_price == entry:
            ties += 1
        elif (sig == "CALL" and exit_price > entry) or (sig == "PUT" and exit_price < entry):
            wins += 1
        else:
            losses += 1

    decided = wins + losses
    win_rate = round((wins / decided) * 100.0, 1) if decided > 0 else None
    return BacktestSummary(
        tested_bars=tested_bars,
        expiry_candles=expiry_candles,
        signals_found=signals_found,
        wins=wins,
        losses=losses,
        ties=ties,
        win_rate_pct=win_rate,
    )


_HHMM_RE = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")


def parse_target_hhmm(target_time_hhmm: str) -> tuple[int, int]:
    """Validate and parse an HH:MM clock string."""
    match = _HHMM_RE.match(target_time_hhmm.strip())
    if not match:
        raise ValueError("target_time must be in HH:MM 24-hour format (e.g. 11:46)")
    return int(match.group(1)), int(match.group(2))


def _build_target_projection(
    enriched: pd.DataFrame,
    eval_idx: int,
    scored: Dict[str, Any],
    mode_cfg: Dict[str, float],
    series: MarketSeries,
    target_time_hhmm: Optional[str],
    tz_offset_minutes: int,
) -> tuple[Optional[Dict[str, Any]], Optional[int]]:
    """Map a user-entered local clock HH:MM to future candle projection or past bar review."""
    if not target_time_hhmm:
        return None, None

    hh, mm = parse_target_hhmm(target_time_hhmm)
    tf_sec = series.timeframe.seconds
    now_local = series.fetched_at_utc - timedelta(minutes=tz_offset_minutes)
    target_local = now_local.replace(hour=hh, minute=mm, second=0, microsecond=0)

    raw_diff = (target_local - now_local).total_seconds()
    if raw_diff < -12 * 3600:
        target_local += timedelta(days=1)

    epoch_local = int(now_local.timestamp())
    bar_floor_epoch = epoch_local - (epoch_local % tf_sec)
    current_bar_local_start = now_local.fromtimestamp(bar_floor_epoch, tz=now_local.tzinfo)
    bar_diff_sec = (target_local - current_bar_local_start).total_seconds()
    window_end = target_local + timedelta(seconds=tf_sec)
    window_label = f"{target_local.strftime('%H:%M')} - {window_end.strftime('%H:%M')}"

    # Past bar lookup when target time is earlier than current forming candle
    if bar_diff_sec < 0:
        target_utc = target_local + timedelta(minutes=tz_offset_minutes)
        timestamps = enriched["timestamp"]
        hist_idx = None
        for i in range(56, len(enriched)):
            bar_ts = timestamps.iloc[i].to_pydatetime()
            if 0.0 <= (target_utc - bar_ts).total_seconds() < tf_sec:
                hist_idx = i
                break
        if hist_idx is None:
            return {
                "target_hhmm": f"{hh:02d}:{mm:02d}",
                "mode": "past_missing",
                "projected_candle": "NOT IN WINDOW",
                "horizon_candles": 0,
                "window_label": window_label,
                "note": f"No fetched {series.timeframe.code} bar matches {hh:02d}:{mm:02d}. Pick an upcoming minute/hour or earlier bar within range.",
                "actual_candle": None,
            }, None

        pre_score = _score_bar(enriched, hist_idx - 1, mode_cfg)
        actual_row = enriched.iloc[hist_idx]
        a_open = round(float(actual_row["open"]), series.pair.decimals)
        a_close = round(float(actual_row["close"]), series.pair.decimals)
        actual_dir = "GREEN" if a_close > a_open else ("RED" if a_close < a_open else "DOJI")
        pre_proj = (
            "GREEN (CALL ▲)"
            if pre_score["signal"] == "CALL"
            else ("RED (PUT ▼)" if pre_score["signal"] == "PUT" else "WAIT / UNCERTAIN")
        )
        return {
            "target_hhmm": f"{hh:02d}:{mm:02d}",
            "mode": "past_review",
            "projected_candle": pre_proj,
            "horizon_candles": 0,
            "window_label": window_label,
            "note": f"Past candle review: pre-bar signal was {pre_score['signal']} ({pre_score['confidence']}%); actual candle formed {actual_dir} ({a_open} -> {a_close}).",
            "actual_candle": {"direction": actual_dir, "open": a_open, "close": a_close},
        }, None

    # Future or current forming candle projection
    horizon = max(1, math.ceil(bar_diff_sec / tf_sec)) if bar_diff_sec > 0 else 1
    if horizon > 15:
        return {
            "target_hhmm": f"{hh:02d}:{mm:02d}",
            "mode": "too_far",
            "projected_candle": "WAIT / TOO FAR",
            "horizon_candles": horizon,
            "window_label": window_label,
            "note": f"{hh:02d}:{mm:02d} is {horizon} candles ahead on {series.timeframe.code} (max reliable horizon: 15 candles). Switch to a larger timeframe or closer time.",
            "actual_candle": None,
        }, None

    if series.is_stale or scored["is_choppy"] or scored["signal"] == "WAIT":
        proj_label = "WAIT / UNCERTAIN"
    elif scored["signal"] == "CALL":
        proj_label = "GREEN (CALL ▲)"
    else:
        proj_label = "RED (PUT ▼)"

    note = (
        f"Target {hh:02d}:{mm:02d} ({window_label}) is {horizon} candle(s) ahead on {series.timeframe.code}. "
        f"Projected candle bias: {proj_label} ({scored['confidence']}% confluence)."
    )
    return {
        "target_hhmm": f"{hh:02d}:{mm:02d}",
        "mode": "future",
        "projected_candle": proj_label,
        "horizon_candles": horizon,
        "window_label": window_label,
        "note": note,
        "actual_candle": None,
    }, horizon


def analyze_market_series(
    series: MarketSeries,
    mode: str = "balanced",
    expiry_candles: int = 1,
    chart_bars: int = 90,
    htf_series: Optional[MarketSeries] = None,
    target_time_hhmm: Optional[str] = None,
    tz_offset_minutes: int = 0,
) -> SignalAnalysis:
    """Analyze a validated MarketSeries and produce a non-repainting signal report."""
    if mode not in STRATEGY_MODES:
        raise ValueError(f"Unsupported strategy mode: {mode}")
    if not (1 <= expiry_candles <= 15):
        raise ValueError("expiry_candles must be between 1 and 15")

    mode_cfg = STRATEGY_MODES[mode]
    enriched = enrich_indicators(series.df)
    cols = {col: enriched[col].to_numpy() for col in enriched.columns}

    # Evaluate the latest confirmed candle: if the last candle was still forming when fetched, step back 1 bar.
    latest_ts = enriched["timestamp"].iloc[-1].to_pydatetime()
    last_bar_age = (series.fetched_at_utc - latest_ts).total_seconds()
    if last_bar_age < series.timeframe.seconds and len(enriched) >= 62:
        eval_idx = len(enriched) - 2
    else:
        eval_idx = len(enriched) - 1

    scored = _score_bar(enriched, eval_idx, mode_cfg, mode_name=mode, cols=cols)
    htf_tf, htf_bias, htf_detail = _compute_htf_bias(htf_series)

    # Apply optional higher-timeframe confirmation adjustment.
    if htf_bias in ("CALL", "PUT"):
        bull_s = scored["bull_score"]
        bear_s = scored["bear_score"]
        if htf_bias == "CALL":
            scored["indicator_consensus"]["total_checked"] += 1
            scored["indicator_consensus"]["call_votes"] += 1
            if bull_s > bear_s:
                bull_s = min(100.0, bull_s + 6.0)
                scored["votes"].append(IndicatorVote(f"HTF Sync ({htf_tf})", "CALL", 6.0, htf_detail))
            else:
                bear_s = max(0.0, bear_s - (16.0 if mode in ("strict", "sniper") else 8.0))
                scored["votes"].append(IndicatorVote(f"HTF Sync ({htf_tf})", "CALL", -8.0, f"Conflicts with {htf_detail}"))
        else:
            scored["indicator_consensus"]["total_checked"] += 1
            scored["indicator_consensus"]["put_votes"] += 1
            if bear_s > bull_s:
                bear_s = min(100.0, bear_s + 6.0)
                scored["votes"].append(IndicatorVote(f"HTF Sync ({htf_tf})", "PUT", 6.0, htf_detail))
            else:
                bull_s = max(0.0, bull_s - (16.0 if mode in ("strict", "sniper") else 8.0))
                scored["votes"].append(IndicatorVote(f"HTF Sync ({htf_tf})", "PUT", -8.0, f"Conflicts with {htf_detail}"))

        scored["bull_score"] = round(bull_s, 1)
        scored["bear_score"] = round(bear_s, 1)
        dom = max(bull_s, bear_s)
        opp = min(bull_s, bear_s)
        scored["confidence"] = round(max(0.0, min(99.0, dom * 0.75 + (dom - opp) * 0.35)), 1)
        scored["signal"] = "WAIT"
        if not scored["is_choppy"] and (dom - opp) >= mode_cfg["min_margin"] and scored["confidence"] >= mode_cfg["min_confidence"]:
            scored["signal"] = "CALL" if bull_s > bear_s else "PUT"

    target_projection, target_horizon = _build_target_projection(
        enriched,
        eval_idx,
        scored,
        mode_cfg,
        series,
        target_time_hhmm,
        tz_offset_minutes,
    )
    effective_expiry = target_horizon if target_horizon is not None else expiry_candles
    if target_projection and target_projection["mode"] == "too_far":
        scored["signal"] = "WAIT"

    backtest = run_backtest(enriched, mode_cfg, expiry_candles=effective_expiry, end_idx=eval_idx, mode_name=mode, cols=cols)

    # Calibrate confidence & grade using actual recent historical win-rate on this pair + timeframe.
    decided = backtest.wins + backtest.losses
    wr = backtest.win_rate_pct
    signal_grade = "WAIT"
    edge_note = ""
    if scored["signal"] != "WAIT":
        if mode == "sniper":
            cons = scored["indicator_consensus"]
            same_votes = cons["call_votes"] if scored["signal"] == "CALL" else cons["put_votes"]
            if htf_bias not in (None, "NEUTRAL", scored["signal"]):
                scored["signal"] = "WAIT"
                signal_grade = "WAIT"
                edge_note = f"Sniper gate: conflicts with higher timeframe ({htf_tf} {htf_bias})."
            elif decided >= 5 and (wr is None or wr < 50.0):
                scored["signal"] = "WAIT"
                signal_grade = "WAIT"
                edge_note = f"Sniper gate: requires >=50% backtest win rate (got {wr if wr is not None else 'N/A'}% over {decided} trades)."
            elif same_votes < 11:
                scored["signal"] = "WAIT"
                signal_grade = "WAIT"
                edge_note = f"Sniper gate: needs >=11 agreeing indicators (got {same_votes})."
            else:
                signal_grade = "GRADE A+" if (wr is not None and wr >= 55.0 and scored["confidence"] >= 72.0) else "GRADE A"
                edge_note = f" Sniper {signal_grade} ({wr if wr is not None else 'N/A'}% win rate over {decided} trades)."
        elif decided >= 10 and wr is not None and wr < 45.0:
            scored["confidence"] = round(min(scored["confidence"], wr + 10.0), 1)
            if mode == "strict":
                scored["signal"] = "WAIT"
                signal_grade = "WAIT"
                edge_note = f"Blocked by Strict quality gate (recent win rate {wr}% < 45% on {series.timeframe.code}). Try Reversion mode or 5m/15m."
            else:
                signal_grade = "LOW EDGE"
                edge_note = f" Low recent win rate ({wr}% on {series.timeframe.code}) — try Reversion mode or higher TF."
        elif wr is not None and decided >= 8 and wr >= 55.0 and scored["confidence"] >= 70.0 and (htf_bias in (None, "NEUTRAL", scored["signal"])):
            signal_grade = "GRADE A+"
        elif (wr is not None and decided >= 8 and wr >= 51.0) or scored["confidence"] >= 72.0:
            signal_grade = "GRADE A"
        else:
            signal_grade = "GRADE B"

    if target_projection and target_projection["mode"] == "future":
        if scored["signal"] == "WAIT":
            target_projection["projected_candle"] = "WAIT / UNCERTAIN"
            if edge_note:
                target_projection["note"] = edge_note
        elif edge_note:
            target_projection["note"] = f"{target_projection['note']} ({edge_note.strip()})"

    eval_row = enriched.iloc[eval_idx]
    latest_row = enriched.iloc[-1]
    candle_time_utc = eval_row["timestamp"].to_pydatetime().isoformat()
    latest_time_utc = latest_row["timestamp"].to_pydatetime().isoformat()

    recent_start = max(0, eval_idx - 29)
    recent_slice = enriched.iloc[recent_start : eval_idx + 1]
    flat_recent = int((recent_slice["high"] == recent_slice["low"]).sum())
    is_wickless_feed = len(recent_slice) >= 20 and flat_recent >= int(0.75 * len(recent_slice))

    if series.is_stale:
        scored["signal"] = "WAIT"
        signal_grade = "WAIT"
        summary_reason = f"Stale feed (no live trade signal): {series.stale_reason}"
    elif is_wickless_feed:
        scored["signal"] = "WAIT"
        scored["confidence"] = round(min(scored["confidence"], 50.0), 1)
        signal_grade = "WAIT"
        summary_reason = (
            f"Wickless/flat {series.timeframe.code} feed ({flat_recent}/{len(recent_slice)} flat bars from "
            f"{series.pair.provider}). Switch to 5m or use real-OHLC pairs (Gold/Crypto/JPY/CAD)."
        )
    elif target_projection and target_projection["mode"] == "too_far":
        signal_grade = "WAIT"
        summary_reason = target_projection["note"]
    elif scored["is_choppy"]:
        signal_grade = "WAIT"
        summary_reason = (
            f"Low volatility / sideways chop (BB width {float(eval_row['bb_width_pct']):.3f}% < "
            f"{mode_cfg['min_bb_width_pct']:.2f}%). Waiting for cleaner breakout."
        )
    elif scored["signal"] == "WAIT":
        summary_reason = edge_note or (
            f"Mixed signals (Bull {scored['bull_score']:.0f} vs Bear {scored['bear_score']:.0f}). "
            f"Confluence below {mode_cfg['min_confidence']:.0f}% threshold."
        )
    else:
        cons = scored["indicator_consensus"]
        aligned = [v.name for v in scored["votes"] if v.bias == scored["signal"]]
        summary_reason = (
            f"[{signal_grade}] {scored['signal']} confluence ({scored['confidence']:.1f}%, "
            f"{cons['call_votes'] if scored['signal'] == 'CALL' else cons['put_votes']}/{cons['total_checked']} indicators) "
            f"backed by: {', '.join(aligned[:5])}.{edge_note}"
        )

    expiry_minutes = (series.timeframe.seconds // 60) * effective_expiry
    suggested_expiry = (
        f"{effective_expiry} candle ({expiry_minutes}m)"
        if expiry_minutes < 60
        else f"{effective_expiry} candle ({expiry_minutes // 60}h)"
    )

    tail = enriched.iloc[max(0, len(enriched) - chart_bars) :]
    dec = series.pair.decimals
    recent_candles: List[Dict[str, Any]] = [
        {
            "time": ts.isoformat(),
            "open": round(float(op), dec),
            "high": round(float(hi), dec),
            "low": round(float(lo), dec),
            "close": round(float(cl), dec),
            "ema_9": round(float(e9), dec),
            "ema_21": round(float(e21), dec),
            "ema_50": round(float(e50), dec),
            "ema_200": round(float(e200), dec),
            "supertrend": round(float(st), dec),
            "supertrend_dir": int(std),
            "bb_upper": round(float(bbu), dec) if pd.notna(bbu) else None,
            "bb_lower": round(float(bbl), dec) if pd.notna(bbl) else None,
            "rsi_14": round(float(rsi14), 2),
            "macd_hist": round(float(mhist), 6),
        }
        for ts, op, hi, lo, cl, e9, e21, e50, e200, st, std, bbu, bbl, rsi14, mhist in zip(
            tail["timestamp"].dt.to_pydatetime(),
            tail["open"].to_numpy(),
            tail["high"].to_numpy(),
            tail["low"].to_numpy(),
            tail["close"].to_numpy(),
            tail["ema_9"].to_numpy(),
            tail["ema_21"].to_numpy(),
            tail["ema_50"].to_numpy(),
            tail["ema_200"].to_numpy(),
            tail["supertrend"].to_numpy(),
            tail["supertrend_dir"].to_numpy(),
            tail["bb_upper"].to_numpy(),
            tail["bb_lower"].to_numpy(),
            tail["rsi_14"].to_numpy(),
            tail["macd_hist"].to_numpy(),
        )
    ]

    metrics = {
        "ema_9": round(float(eval_row["ema_9"]), series.pair.decimals),
        "ema_21": round(float(eval_row["ema_21"]), series.pair.decimals),
        "ema_50": round(float(eval_row["ema_50"]), series.pair.decimals),
        "ema_200": round(float(eval_row["ema_200"]), series.pair.decimals),
        "adx_14": round(float(eval_row["adx_14"]), 2),
        "rsi_14": round(float(eval_row["rsi_14"]), 2),
        "macd": round(float(eval_row["macd"]), 6),
        "macd_signal": round(float(eval_row["macd_signal"]), 6),
        "stoch_k": round(float(eval_row["stoch_k"]), 2),
        "stoch_d": round(float(eval_row["stoch_d"]), 2),
        "cci_20": round(float(eval_row["cci_20"]), 2),
        "mfi_14": round(float(eval_row["mfi_14"]), 2),
        "bb_width_pct": round(float(eval_row["bb_width_pct"]), 4),
        "atr_pct": round(float(eval_row["atr_pct"]), 4),
    }

    support_level = round(float(eval_row["swing_low_20"]), series.pair.decimals)
    resistance_level = round(float(eval_row["swing_high_20"]), series.pair.decimals)

    return SignalAnalysis(
        pair=series.pair.pair,
        category=series.pair.category,
        provider=series.pair.provider,
        timeframe=series.timeframe.code,
        strategy_mode=mode,
        signal=scored["signal"],
        confidence=scored["confidence"],
        bull_score=scored["bull_score"],
        bear_score=scored["bear_score"],
        entry_price=round(float(eval_row["close"]), series.pair.decimals),
        live_price=round(float(latest_row["close"]), series.pair.decimals),
        decimals=series.pair.decimals,
        candle_time_utc=candle_time_utc,
        latest_time_utc=latest_time_utc,
        candle_pattern=scored["candle_pattern"],
        is_choppy=scored["is_choppy"],
        is_stale=series.is_stale,
        stale_reason=series.stale_reason,
        suggested_expiry=suggested_expiry,
        summary_reason=summary_reason,
        htf_timeframe=htf_tf,
        htf_bias=htf_bias,
        signal_grade=signal_grade,
        support_level=support_level,
        resistance_level=resistance_level,
        indicator_consensus=scored["indicator_consensus"],
        target_projection=target_projection,
        votes=scored["votes"],
        metrics=metrics,
        backtest=backtest,
        recent_candles=recent_candles,
    )

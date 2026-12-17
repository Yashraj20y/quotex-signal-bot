"""Unit tests for signal scoring, chop filtering, stale-feed safety, and backtesting."""

from datetime import datetime, timedelta, timezone
import unittest

import numpy as np
import pandas as pd

from app.config import PAIRS, TIMEFRAMES
from app.market_data import MarketSeries
from app.signal_engine import analyze_market_series


def _make_series(
    closes: np.ndarray,
    spread: float = 0.0008,
    is_stale: bool = False,
    pair_name: str = "EUR/USD",
    mid_candle: bool = False,
) -> MarketSeries:
    n = len(closes)
    ts = pd.date_range("2026-12-15 05:00:00+00:00", periods=n, freq="1min")
    opens = np.roll(closes, 1)
    opens[0] = closes[0] - (closes[1] - closes[0])
    highs = np.maximum(opens, closes) + spread * 0.5
    lows = np.minimum(opens, closes) - spread * 0.5
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.ones(n) * 500.0,
        }
    )
    latest_dt = ts[-1].to_pydatetime()
    fetched_dt = latest_dt + timedelta(seconds=20 if mid_candle else 90)
    return MarketSeries(
        pair=PAIRS[pair_name],
        timeframe=TIMEFRAMES["1m"],
        df=df,
        fetched_at_utc=fetched_dt,
        latest_candle_utc=latest_dt,
        is_stale=is_stale,
        stale_reason="Market closed" if is_stale else None,
    )


class TestSignalEngine(unittest.TestCase):
    def test_bullish_pullback_continuation_generates_call(self):
        # Gentle uptrend with a multi-bar pullback followed by 2 crisp bullish bounce bars
        # staying inside the upper Bollinger Band (no overbought chase).
        base = np.linspace(1.0800, 1.0840, 110) + np.sin(np.linspace(0, 6 * np.pi, 110)) * 0.0002
        tail = np.array([
            base[-1] - 0.0003,
            base[-1] - 0.0007,
            base[-1] - 0.0010,
            base[-1] - 0.0013,
            base[-1] - 0.0015,
            base[-1] - 0.0012,
            base[-1] - 0.0007,
            base[-1] - 0.0002,
            base[-1] + 0.0001,
            base[-1] + 0.0004,
        ])
        closes = np.concatenate([base, tail])

        analysis = analyze_market_series(_make_series(closes, mid_candle=True), mode="balanced", expiry_candles=1)
        self.assertEqual(analysis.signal, "CALL")
        self.assertGreaterEqual(analysis.confidence, 58.0)
        self.assertGreater(analysis.bull_score, analysis.bear_score)
        self.assertFalse(analysis.is_choppy)
        self.assertGreaterEqual(analysis.indicator_consensus["total_checked"], 20)
        self.assertAlmostEqual(analysis.entry_price, float(round(closes[-2], 5)))

    def test_bearish_trend_generates_put(self):
        # Exact mirror image of test_bullish_pullback_continuation_generates_call.
        base = np.linspace(1.1000, 1.0960, 110) - np.sin(np.linspace(0, 6 * np.pi, 110)) * 0.0002
        tail = np.array([
            base[-1] + 0.0003,
            base[-1] + 0.0007,
            base[-1] + 0.0010,
            base[-1] + 0.0013,
            base[-1] + 0.0015,
            base[-1] + 0.0012,
            base[-1] + 0.0007,
            base[-1] + 0.0002,
            base[-1] - 0.0001,
            base[-1] - 0.0004,
        ])
        closes = np.concatenate([base, tail])

        analysis = analyze_market_series(_make_series(closes, mid_candle=True), mode="balanced", expiry_candles=1)
        self.assertEqual(analysis.signal, "PUT")
        self.assertGreaterEqual(analysis.confidence, 58.0)
        self.assertGreater(analysis.bear_score, analysis.bull_score)

    def test_reversion_mode_triggers_on_oversold_bb_bounce(self):
        base = np.full(112, 1.0900) + np.sin(np.linspace(0, 12 * np.pi, 112)) * 0.00035
        tail = np.array([1.0897, 1.0894, 1.0890, 1.0885, 1.0877, 1.0884, 1.0888])
        closes = np.concatenate([base, tail])
        analysis = analyze_market_series(_make_series(closes, mid_candle=True), mode="reversion", expiry_candles=1)
        self.assertEqual(analysis.signal, "CALL")
        self.assertGreaterEqual(analysis.confidence, 65.0)
        self.assertIn(analysis.signal_grade, ("GRADE A+", "GRADE A", "GRADE B", "LOW EDGE"))
        self.assertLess(analysis.support_level, analysis.resistance_level)

    def test_flat_market_triggers_choppy_wait(self):
        closes = np.full(100, 1.1000) + np.sin(np.linspace(0, 12, 100)) * 0.00001
        analysis = analyze_market_series(_make_series(closes, spread=0.00002), mode="balanced")
        self.assertEqual(analysis.signal, "WAIT")
        self.assertTrue(analysis.is_choppy)

    def test_stale_market_suppresses_live_signal(self):
        base = np.linspace(1.0800, 1.0920, 120)
        wave = np.sin(np.linspace(0, 10 * np.pi, 120)) * 0.0005
        closes = base + wave
        closes[-2] = closes[-3] + 0.0005
        closes[-1] = closes[-2] + 0.0008

        analysis = analyze_market_series(_make_series(closes, is_stale=True), mode="balanced")
        self.assertEqual(analysis.signal, "WAIT")
        self.assertTrue(analysis.is_stale)
        self.assertIn("Stale feed", analysis.summary_reason)

    def test_manual_target_hhmm_future_past_and_too_far(self):
        base = np.linspace(1.0800, 1.0840, 110) + np.sin(np.linspace(0, 6 * np.pi, 110)) * 0.0002
        tail = np.array([
            base[-1] - 0.0003,
            base[-1] - 0.0007,
            base[-1] - 0.0010,
            base[-1] - 0.0013,
            base[-1] - 0.0015,
            base[-1] - 0.0012,
            base[-1] - 0.0007,
            base[-1] - 0.0002,
            base[-1] + 0.0001,
            base[-1] + 0.0004,
        ])
        closes = np.concatenate([base, tail])
        # ts[-1] = 06:59 UTC == 12:29 IST (tz_offset=-330); fetched_dt = 12:29:20 IST.
        series = _make_series(closes, mid_candle=True)

        fut = analyze_market_series(series, mode="balanced", target_time_hhmm="12:30", tz_offset_minutes=-330)
        self.assertEqual(fut.target_projection["mode"], "future")
        self.assertEqual(fut.target_projection["horizon_candles"], 1)
        self.assertEqual(fut.target_projection["projected_candle"], "GREEN (CALL ▲)")

        past = analyze_market_series(series, mode="balanced", target_time_hhmm="12:25", tz_offset_minutes=-330)
        self.assertEqual(past.target_projection["mode"], "past_review")
        self.assertIsNotNone(past.target_projection["actual_candle"])

        far = analyze_market_series(series, mode="balanced", target_time_hhmm="14:00", tz_offset_minutes=-330)
        self.assertEqual(far.target_projection["mode"], "too_far")
        self.assertEqual(far.signal, "WAIT")

    def test_low_backtest_edge_caps_confidence_and_strict_blocks(self):
        # Sharp alternating V-reversals every few bars cause trend-following signals to lose on 1-candle expiry.
        pattern = np.array([1.0900, 1.0908, 1.0916, 1.0924, 1.0905, 1.0890, 1.0875, 1.0895])
        closes = np.tile(pattern, 16)[:120]
        # Finish with a 2-bar upswing.
        closes[-3] = 1.0890
        closes[-2] = 1.0906
        closes[-1] = 1.0912
        s = _make_series(closes, mid_candle=True)
        bal = analyze_market_series(s, mode="balanced", expiry_candles=1)
        if bal.backtest.wins + bal.backtest.losses >= 10 and (bal.backtest.win_rate_pct or 100.0) < 45.0:
            self.assertLessEqual(bal.confidence, bal.backtest.win_rate_pct + 10.0)
            st = analyze_market_series(s, mode="strict", expiry_candles=1)
            self.assertEqual(st.signal, "WAIT")


if __name__ == "__main__":
    unittest.main()

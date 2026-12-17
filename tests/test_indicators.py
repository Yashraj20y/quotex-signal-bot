"""Unit tests for technical indicators and candlestick pattern detection."""

import unittest
import numpy as np
import pandas as pd

from app.indicators import (
    classify_candle_pattern,
    compute_bollinger_bands,
    compute_ema,
    compute_macd,
    compute_rsi,
    compute_stochastic,
    enrich_indicators,
)


class TestIndicators(unittest.TestCase):
    def test_rsi_flat_series_is_neutral(self):
        close = pd.Series([1.1000] * 40)
        rsi = compute_rsi(close, 14)
        self.assertAlmostEqual(float(rsi.iloc[-1]), 50.0, places=4)

    def test_rsi_strong_uptrend_is_high(self):
        close = pd.Series(np.linspace(1.0, 1.5, 60))
        rsi = compute_rsi(close, 14)
        self.assertGreater(float(rsi.iloc[-1]), 80.0)

    def test_ema_and_macd_track_trend(self):
        close = pd.Series(np.linspace(100.0, 130.0, 80))
        ema9 = compute_ema(close, 9)
        ema21 = compute_ema(close, 21)
        macd_line, signal_line, hist = compute_macd(close)
        self.assertGreater(float(ema9.iloc[-1]), float(ema21.iloc[-1]))
        self.assertGreater(float(macd_line.iloc[-1]), 0.0)
        self.assertGreater(float(signal_line.iloc[-1]), 0.0)
        self.assertGreaterEqual(float(hist.iloc[-1]), -1e-9)

    def test_bollinger_and_stochastic_ranges(self):
        n = 80
        close = pd.Series(100.0 + np.sin(np.linspace(0, 6 * np.pi, n)) * 2.0)
        high = close + 0.5
        low = close - 0.5
        mid, upper, lower, width = compute_bollinger_bands(close)
        self.assertGreater(float(upper.iloc[-1]), float(mid.iloc[-1]))
        self.assertLess(float(lower.iloc[-1]), float(mid.iloc[-1]))
        self.assertGreater(float(width.iloc[-1]), 0.0)

        k, d = compute_stochastic(high, low, close)
        self.assertTrue(0.0 <= float(k.iloc[-1]) <= 100.0)
        self.assertTrue(0.0 <= float(d.iloc[-1]) <= 100.0)

    def test_candle_pattern_classification(self):
        self.assertEqual(
            classify_candle_pattern(10.5, 10.6, 9.9, 10.0, 9.95, 10.8, 9.9, 10.7),
            "BULLISH_ENGULFING",
        )
        self.assertEqual(
            classify_candle_pattern(10.0, 10.6, 9.9, 10.5, 10.55, 10.6, 9.8, 9.9),
            "BEARISH_ENGULFING",
        )
        self.assertEqual(
            classify_candle_pattern(10.0, 10.2, 9.9, 10.1, 10.1, 10.25, 9.4, 10.2),
            "BULLISH_PIN",
        )
        self.assertEqual(
            classify_candle_pattern(10.2, 10.3, 10.0, 10.1, 10.1, 10.9, 10.0, 10.05),
            "BEARISH_PIN",
        )

    def test_enrich_indicators_attaches_expected_columns(self):
        n = 80
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-01-01", periods=n, freq="1min", tz="UTC"),
                "open": np.linspace(1.10, 1.12, n),
                "high": np.linspace(1.101, 1.121, n),
                "low": np.linspace(1.099, 1.119, n),
                "close": np.linspace(1.1005, 1.1205, n),
                "volume": np.ones(n) * 100,
            }
        )
        enriched = enrich_indicators(df)
        for col in (
            "ema_5", "ema_9", "ema_21", "ema_50", "ema_200",
            "supertrend", "supertrend_dir", "adx_14", "plus_di", "minus_di",
            "rsi_7", "rsi_14", "rsi_21", "stoch_rsi",
            "macd", "macd_fast", "bb_upper", "kc_upper",
            "stoch_k", "cci_20", "williams_r", "roc_9", "ao", "atr_14",
            "mfi_14", "swing_high_20", "swing_low_20",
        ):
            self.assertIn(col, enriched.columns)


if __name__ == "__main__":
    unittest.main()

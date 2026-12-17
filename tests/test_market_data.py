"""Unit tests for public market data fetching, Bybit Gold parsing, fallback, and OTC guard."""

from datetime import datetime, timezone
import unittest

from app.market_data import MarketDataError, fetch_market_series


class _FakeResponse:
    def __init__(self, status_code: int, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, bybit_ok: bool = True):
        self.bybit_ok = bybit_ok

    def get(self, url, params=None, headers=None, timeout=10.0):
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        if "bybit.com" in url:
            if not self.bybit_ok:
                return _FakeResponse(503, {})
            # Bybit returns newest-first klines.
            rows = [
                [
                    str(now_ms - i * 60_000),
                    str(3660.0 + (70 - i) * 0.1),
                    str(3660.8 + (70 - i) * 0.1),
                    str(3659.5 + (70 - i) * 0.1),
                    str(3660.3 + (70 - i) * 0.1),
                    "1.25",
                    "4575.0",
                ]
                for i in range(75)
            ]
            return _FakeResponse(200, {"retCode": 0, "retMsg": "OK", "result": {"list": rows}})

        if "binance.com" in url:
            rows = [
                [
                    now_ms - (74 - i) * 60_000,
                    str(3661.0 + i * 0.1),
                    str(3661.8 + i * 0.1),
                    str(3660.5 + i * 0.1),
                    str(3661.4 + i * 0.1),
                    "0.95",
                ]
                for i in range(75)
            ]
            return _FakeResponse(200, rows)

        return _FakeResponse(404, {})


class TestMarketData(unittest.TestCase):
    def test_xau_usd_uses_realtime_bybit_and_sorts_chronologically(self):
        series = fetch_market_series("XAU/USD", "1m", use_cache=False, session=_FakeSession(bybit_ok=True))
        self.assertEqual(series.pair.provider, "bybit")
        self.assertEqual(series.pair.symbol, "XAUTUSDT")
        self.assertFalse(series.is_stale)
        self.assertTrue(series.df["timestamp"].is_monotonic_increasing)
        self.assertEqual(len(series.df), 75)

    def test_xau_usd_falls_back_to_binance_paxg_when_bybit_unavailable(self):
        series = fetch_market_series("XAU/USD", "1m", use_cache=False, session=_FakeSession(bybit_ok=False))
        self.assertEqual(series.pair.provider, "binance")
        self.assertEqual(series.pair.symbol, "PAXGUSDT")
        self.assertFalse(series.is_stale)
        self.assertEqual(len(series.df), 75)

    def test_otc_pair_is_explicitly_rejected(self):
        with self.assertRaises(MarketDataError):
            fetch_market_series("EUR/USD (OTC)", "1m", use_cache=False)


if __name__ == "__main__":
    unittest.main()

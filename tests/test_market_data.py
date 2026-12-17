"""Unit tests for public market data fetching, multi-provider fallbacks, and OTC guard."""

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
    def __init__(self, bybit_ok: bool = True, binance_status: int = 200, kraken_ok: bool = True):
        self.bybit_ok = bybit_ok
        self.binance_status = binance_status
        self.kraken_ok = kraken_ok

    def get(self, url, params=None, headers=None, timeout=10.0):
        now_s = int(datetime.now(timezone.utc).timestamp())
        now_ms = now_s * 1000
        if "bybit.com" in url:
            if not self.bybit_ok:
                return _FakeResponse(451, {})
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
            if self.binance_status != 200:
                return _FakeResponse(self.binance_status, {})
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

        if "kraken.com" in url:
            if not self.kraken_ok:
                return _FakeResponse(503, {})
            rows = [
                [
                    now_s - (74 - i) * 60,
                    str(45000.0 + i * 2.0),
                    str(45005.0 + i * 2.0),
                    str(44995.0 + i * 2.0),
                    str(45001.0 + i * 2.0),
                    str(45000.0 + i * 2.0),
                    "1.5",
                    10,
                ]
                for i in range(75)
            ]
            return _FakeResponse(200, {"error": [], "result": {"XXBTZUSD": rows, "last": now_s}})

        if "yahoo.com" in url:
            ts = [now_s - (74 - i) * 60 for i in range(75)]
            closes = [45000.0 + i * 1.5 for i in range(75)]
            return _FakeResponse(
                200,
                {
                    "chart": {
                        "result": [
                            {
                                "timestamp": ts,
                                "indicators": {
                                    "quote": [
                                        {
                                            "open": closes,
                                            "high": [c + 2.0 for c in closes],
                                            "low": [c - 2.0 for c in closes],
                                            "close": closes,
                                            "volume": [100.0] * 75,
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                },
            )

        return _FakeResponse(404, {})


class TestMarketData(unittest.TestCase):
    def test_xau_usd_uses_realtime_bybit_and_sorts_chronologically(self):
        series = fetch_market_series("XAU/USD", "1m", use_cache=False, session=_FakeSession(bybit_ok=True))
        self.assertEqual(series.pair.provider, "bybit")
        self.assertEqual(series.pair.symbol, "XAUTUSDT")
        self.assertFalse(series.is_stale)
        self.assertTrue(series.df["timestamp"].is_monotonic_increasing)
        self.assertEqual(len(series.df), 75)

    def test_xau_usd_falls_back_to_kraken_when_bybit_blocked(self):
        series = fetch_market_series("XAU/USD", "1m", use_cache=False, session=_FakeSession(bybit_ok=False, kraken_ok=True))
        self.assertEqual(series.pair.provider, "kraken")
        self.assertEqual(series.pair.symbol, "PAXGUSD")
        self.assertFalse(series.is_stale)
        self.assertEqual(len(series.df), 75)

    def test_crypto_falls_back_to_kraken_and_yahoo_on_binance_451(self):
        s_kraken = fetch_market_series(
            "BTC/USD",
            "1m",
            use_cache=False,
            session=_FakeSession(binance_status=451, kraken_ok=True),
        )
        self.assertEqual(s_kraken.pair.provider, "kraken")
        self.assertEqual(s_kraken.pair.symbol, "XBTUSD")

        s_yahoo = fetch_market_series(
            "ETH/USD",
            "1m",
            use_cache=False,
            session=_FakeSession(binance_status=451, kraken_ok=False),
        )
        self.assertEqual(s_yahoo.pair.provider, "yahoo")
        self.assertEqual(s_yahoo.pair.symbol, "ETH-USD")

    def test_otc_pair_is_explicitly_rejected(self):
        with self.assertRaises(MarketDataError):
            fetch_market_series("EUR/USD (OTC)", "1m", use_cache=False)


if __name__ == "__main__":
    unittest.main()

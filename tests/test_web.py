"""Flask dashboard & API route tests with deterministic mocked market data."""

from datetime import datetime, timezone
import unittest

import numpy as np
import pandas as pd

from app.config import PAIRS, TIMEFRAMES
from app.market_data import MarketDataError, MarketSeries
from app.web import create_app


def _fake_fetcher(pair_name: str, timeframe_code: str, use_cache: bool) -> MarketSeries:
    if pair_name == "USD/CHF":
        raise MarketDataError("Simulated upstream outage")
    n = 120
    ts = pd.date_range("2026-12-15 05:00:00+00:00", periods=n, freq="1min")
    closes = np.linspace(1.0800, 1.0920, n) + np.sin(np.linspace(0, 10 * np.pi, n)) * 0.0004
    opens = np.roll(closes, 1)
    opens[0] = closes[0] - 0.0001
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "open": opens,
            "high": np.maximum(opens, closes) + 0.0004,
            "low": np.minimum(opens, closes) - 0.0004,
            "close": closes,
            "volume": np.ones(n) * 300.0,
        }
    )
    return MarketSeries(
        pair=PAIRS[pair_name],
        timeframe=TIMEFRAMES[timeframe_code],
        df=df,
        fetched_at_utc=datetime(2026, 12, 15, 7, 30, tzinfo=timezone.utc),
        latest_candle_utc=ts[-1].to_pydatetime(),
        is_stale=False,
    )


class TestWebApp(unittest.TestCase):
    def setUp(self):
        self.app = create_app(fetcher=_fake_fetcher, dashboard_password="")
        self.client = self.app.test_client()

    def test_index_renders(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Quotex Real-Market Signal Scanner", res.data)

    def test_api_pairs_lists_catalog(self):
        res = self.client.get("/api/pairs")
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertGreaterEqual(len(payload["pairs"]), 10)
        self.assertEqual(len(payload["timeframes"]), 7)

    def test_api_scan_single_pair(self):
        res = self.client.get("/api/scan?pair=EUR/USD&timeframe=1m&mode=balanced&expiry=1&htf_sync=1&target_time=12:30&tz_offset=-330")
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(len(payload["results"]), 1)
        self.assertEqual(payload["results"][0]["pair"], "EUR/USD")
        self.assertEqual(payload["results"][0]["htf_timeframe"], "5m")
        self.assertEqual(payload["results"][0]["target_projection"]["target_hhmm"], "12:30")
        self.assertGreaterEqual(payload["results"][0]["indicator_consensus"]["total_checked"], 20)
        self.assertIn("recent_candles", payload["results"][0])

    def test_api_scan_all_collects_errors_gracefully(self):
        res = self.client.get("/api/scan?pair=ALL&timeframe=5m&mode=strict&expiry=2")
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(len(payload["errors"]), 1)
        self.assertEqual(payload["errors"][0]["pair"], "USD/CHF")
        self.assertEqual(len(payload["results"]), len(PAIRS) - 1)

    def test_api_scan_rejects_invalid_params(self):
        self.assertEqual(self.client.get("/api/scan?timeframe=2m").status_code, 400)
        self.assertEqual(self.client.get("/api/scan?mode=aggressive").status_code, 400)
        self.assertEqual(self.client.get("/api/scan?expiry=9").status_code, 400)
        self.assertEqual(self.client.get("/api/scan?pair=UNKNOWN").status_code, 400)
        self.assertEqual(self.client.get("/api/scan?target_time=25:99").status_code, 400)
        otc_res = self.client.get("/api/scan?pair=EUR/USD%20(OTC)")
        self.assertEqual(otc_res.status_code, 400)
        self.assertIn("OTC", otc_res.get_json()["error"])


class TestWebAuth(unittest.TestCase):
    def setUp(self):
        self.app = create_app(fetcher=_fake_fetcher, dashboard_password="yash10")
        self.client = self.app.test_client()

    def test_requires_password_until_login_and_locks_on_logout(self):
        # Unauthenticated requests are blocked.
        home = self.client.get("/")
        self.assertEqual(home.status_code, 302)
        self.assertIn("/login", home.headers["Location"])

        api = self.client.get("/api/scan?pair=EUR/USD")
        self.assertEqual(api.status_code, 401)

        # Wrong password fails cleanly.
        bad = self.client.post("/login", data={"password": "wrong"})
        self.assertEqual(bad.status_code, 401)

        # Correct password unlocks both dashboard and API.
        ok = self.client.post("/login", data={"password": "yash10"}, follow_redirects=True)
        self.assertEqual(ok.status_code, 200)
        self.assertIn(b"Quotex Real-Market Signal Scanner", ok.data)
        self.assertEqual(self.client.get("/api/scan?pair=EUR/USD").status_code, 200)

        # Logout locks dashboard again.
        out = self.client.post("/logout")
        self.assertEqual(out.status_code, 302)
        self.assertEqual(self.client.get("/api/scan?pair=EUR/USD").status_code, 401)


if __name__ == "__main__":
    unittest.main()

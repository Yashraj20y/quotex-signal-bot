"""Sanctioned public market data fetchers for Forex, Commodities, and Crypto."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import threading
import time
from typing import Dict, Optional, Tuple

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from app.config import PAIRS, TIMEFRAMES, PairConfig, TimeframeConfig


YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
BYBIT_KLINES_URL = "https://api.bybit.com/v5/market/kline"
KRAKEN_OHLC_URL = "https://api.kraken.com/0/public/OHLC"
DEFAULT_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


class MarketDataError(RuntimeError):
    """Raised when public OHLCV data cannot be retrieved or parsed."""


class ProviderBlockedError(MarketDataError):
    """Raised when a regional/legal HTTP 451/403 block occurs on an endpoint."""


@dataclass
class MarketSeries:
    """Container holding validated OHLCV candles and freshness metadata."""

    pair: PairConfig
    timeframe: TimeframeConfig
    df: pd.DataFrame
    fetched_at_utc: datetime
    latest_candle_utc: datetime
    is_stale: bool
    stale_reason: Optional[str] = None


# Shared connection-pooled HTTP session + thread-safe short cache.
_SESSION = requests.Session()
_ADAPTER = HTTPAdapter(pool_connections=20, pool_maxsize=20)
_SESSION.mount("https://", _ADAPTER)
_SESSION.mount("http://", _ADAPTER)
_CACHE_LOCK = threading.Lock()
_CACHE: Dict[Tuple[str, str], Tuple[float, MarketSeries]] = {}
_CACHE_TTL_SECONDS = 8.0
_GEO_BLOCKED_UNTIL: Dict[str, float] = {}
_GEO_BLOCK_SECONDS = 600.0


def _evaluate_staleness(
    latest_candle_utc: datetime,
    now_utc: datetime,
    timeframe: TimeframeConfig,
    pair: PairConfig,
) -> Tuple[bool, Optional[str]]:
    """Determine whether the newest bar is too old for live scanning."""
    age_seconds = max(0.0, (now_utc - latest_candle_utc).total_seconds())
    # Allow up to 4x timeframe + 180s buffer for public feed lag.
    max_allowed = max(300.0, timeframe.seconds * 4 + 180.0)
    if age_seconds > max_allowed:
        mins = int(age_seconds // 60)
        hint = (
            "Forex markets may be closed (weekend or holiday)."
            if pair.provider == "yahoo" and pair.category == "Forex"
            else "Public market feed appears delayed."
        )
        return True, f"Latest candle is {mins}m old. {hint}"
    return False, None


def fetch_yahoo_ohlcv(
    pair: PairConfig,
    timeframe: TimeframeConfig,
    session: Optional[requests.Session] = None,
    timeout: float = 6.0,
) -> pd.DataFrame:
    """Fetch OHLCV candles from Yahoo Finance public chart API."""
    client = session or _SESSION
    params = {
        "interval": timeframe.yahoo_interval,
        "range": timeframe.yahoo_range,
        "includePrePost": "false",
    }
    resp = client.get(
        YAHOO_CHART_URL.format(symbol=pair.symbol),
        params=params,
        headers=DEFAULT_HEADERS,
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise MarketDataError(f"Yahoo Finance returned HTTP {resp.status_code} for {pair.pair}")

    payload = resp.json()
    chart = payload.get("chart", {})
    if chart.get("error"):
        raise MarketDataError(f"Yahoo error for {pair.pair}: {chart['error']}")

    results = chart.get("result") or []
    if not results:
        raise MarketDataError(f"No chart data returned for {pair.pair}")

    result = results[0]
    timestamps = result.get("timestamp") or []
    quotes = (result.get("indicators") or {}).get("quote") or []
    if not timestamps or not quotes:
        raise MarketDataError(f"Empty OHLCV payload for {pair.pair}")

    quote = quotes[0]
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(timestamps, unit="s", utc=True),
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": quote.get("close"),
            "volume": quote.get("volume"),
        }
    )
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).astype(float)
    if timeframe.code == "3m":
        df = _resample_ohlcv(df, "3min")
    return df


def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample 1-minute OHLCV candles into higher minute intervals such as 3min."""
    if df.empty:
        return df
    res = (
        df.set_index("timestamp")
        .resample(rule)
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    return res


def fetch_binance_ohlcv(
    pair: PairConfig,
    timeframe: TimeframeConfig,
    session: Optional[requests.Session] = None,
    timeout: float = 6.0,
) -> pd.DataFrame:
    """Fetch OHLCV candles from Binance public spot klines API."""
    client = session or _SESSION
    params = {
        "symbol": pair.symbol,
        "interval": timeframe.binance_interval,
        "limit": timeframe.binance_limit,
    }
    resp = client.get(BINANCE_KLINES_URL, params=params, timeout=timeout)
    if resp.status_code in (403, 451):
        raise ProviderBlockedError(f"Binance returned HTTP {resp.status_code} for {pair.pair}")
    if resp.status_code != 200:
        raise MarketDataError(f"Binance returned HTTP {resp.status_code} for {pair.pair}")

    rows = resp.json()
    if not isinstance(rows, list) or not rows:
        raise MarketDataError(f"Empty klines returned for {pair.pair}")

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([int(r[0]) for r in rows], unit="ms", utc=True),
            "open": [float(r[1]) for r in rows],
            "high": [float(r[2]) for r in rows],
            "low": [float(r[3]) for r in rows],
            "close": [float(r[4]) for r in rows],
            "volume": [float(r[5]) for r in rows],
        }
    )
    df = df.reset_index(drop=True)
    if timeframe.code == "3m":
        df = _resample_ohlcv(df, "3min")
    return df


def fetch_bybit_ohlcv(
    pair: PairConfig,
    timeframe: TimeframeConfig,
    session: Optional[requests.Session] = None,
    timeout: float = 6.0,
) -> pd.DataFrame:
    """Fetch OHLCV candles from Bybit public spot klines API."""
    client = session or _SESSION
    params = {
        "category": "spot",
        "symbol": pair.symbol,
        "interval": timeframe.bybit_interval,
        "limit": timeframe.bybit_limit,
    }
    resp = client.get(BYBIT_KLINES_URL, params=params, timeout=timeout)
    if resp.status_code in (403, 451):
        raise ProviderBlockedError(f"Bybit returned HTTP {resp.status_code} for {pair.pair}")
    if resp.status_code != 200:
        raise MarketDataError(f"Bybit returned HTTP {resp.status_code} for {pair.pair}")

    payload = resp.json()
    if payload.get("retCode") != 0:
        raise MarketDataError(f"Bybit error for {pair.pair}: {payload.get('retMsg')}")

    rows = (payload.get("result") or {}).get("list") or []
    if not isinstance(rows, list) or not rows:
        raise MarketDataError(f"Empty klines returned for {pair.pair}")

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([int(r[0]) for r in rows], unit="ms", utc=True),
            "open": [float(r[1]) for r in rows],
            "high": [float(r[2]) for r in rows],
            "low": [float(r[3]) for r in rows],
            "close": [float(r[4]) for r in rows],
            "volume": [float(r[5]) for r in rows],
        }
    )
    df = df.reset_index(drop=True)
    if timeframe.code == "3m":
        df = _resample_ohlcv(df, "3min")
    return df


def fetch_kraken_ohlcv(
    pair: PairConfig,
    timeframe: TimeframeConfig,
    session: Optional[requests.Session] = None,
    timeout: float = 6.0,
) -> pd.DataFrame:
    """Fetch OHLCV candles from Kraken public REST OHLC API."""
    client = session or _SESSION
    params = {
        "pair": pair.symbol,
        "interval": timeframe.kraken_interval,
    }
    resp = client.get(KRAKEN_OHLC_URL, params=params, timeout=timeout)
    if resp.status_code in (403, 451):
        raise ProviderBlockedError(f"Kraken returned HTTP {resp.status_code} for {pair.pair}")
    if resp.status_code != 200:
        raise MarketDataError(f"Kraken returned HTTP {resp.status_code} for {pair.pair}")

    payload = resp.json()
    if payload.get("error"):
        raise MarketDataError(f"Kraken error for {pair.pair}: {payload['error']}")

    result = payload.get("result") or {}
    rows = next((v for k, v in result.items() if k != "last" and isinstance(v, list)), [])
    if not rows:
        raise MarketDataError(f"Empty Kraken OHLC returned for {pair.pair}")

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([int(r[0]) for r in rows], unit="s", utc=True),
            "open": [float(r[1]) for r in rows],
            "high": [float(r[2]) for r in rows],
            "low": [float(r[3]) for r in rows],
            "close": [float(r[4]) for r in rows],
            "volume": [float(r[6]) for r in rows],
        }
    )
    df = df.reset_index(drop=True)
    if timeframe.code == "3m":
        df = _resample_ohlcv(df, "3min")
    return df


def _fetch_from_provider(
    pair: PairConfig,
    timeframe: TimeframeConfig,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Dispatch OHLCV fetch to the configured public provider."""
    try:
        if pair.provider == "yahoo":
            return fetch_yahoo_ohlcv(pair, timeframe, session=session)
        if pair.provider == "binance":
            return fetch_binance_ohlcv(pair, timeframe, session=session)
        if pair.provider == "bybit":
            return fetch_bybit_ohlcv(pair, timeframe, session=session)
        if pair.provider == "kraken":
            return fetch_kraken_ohlcv(pair, timeframe, session=session)
    except requests.RequestException as exc:
        raise MarketDataError(f"{pair.provider.title()} network error for {pair.pair}: {exc}") from exc
    raise MarketDataError(f"Unknown data provider: {pair.provider}")


def fetch_market_series(
    pair_name: str,
    timeframe_code: str = "1m",
    use_cache: bool = True,
    session: Optional[requests.Session] = None,
) -> MarketSeries:
    """Fetch and validate OHLCV series for any configured pair and timeframe."""
    if "OTC" in pair_name.upper():
        raise MarketDataError(
            f"Unofficial OTC pair '{pair_name}' is not supported; only official public market pairs are scanned."
        )
    if pair_name not in PAIRS:
        raise MarketDataError(f"Unsupported pair: {pair_name}")
    if timeframe_code not in TIMEFRAMES:
        raise MarketDataError(f"Unsupported timeframe: {timeframe_code}")

    pair = PAIRS[pair_name]
    timeframe = TIMEFRAMES[timeframe_code]
    cache_key = (pair_name, timeframe_code)

    if use_cache:
        with _CACHE_LOCK:
            cached = _CACHE.get(cache_key)
            if cached and (time.monotonic() - cached[0]) <= _CACHE_TTL_SECONDS:
                return cached[1]

    candidates = [(pair.provider, pair.symbol)] + list(pair.fallbacks)
    now_mono = time.monotonic()
    last_error: Optional[Exception] = None
    active_pair = pair
    df: Optional[pd.DataFrame] = None

    for prov, sym in candidates:
        if session is None:
            with _CACHE_LOCK:
                if _GEO_BLOCKED_UNTIL.get(prov, 0.0) > now_mono:
                    continue
        candidate_pair = replace(pair, provider=prov, symbol=sym)
        try:
            df = _fetch_from_provider(candidate_pair, timeframe, session=session)
            active_pair = candidate_pair
            break
        except ProviderBlockedError as exc:
            last_error = exc
            if session is None:
                with _CACHE_LOCK:
                    _GEO_BLOCKED_UNTIL[prov] = time.monotonic() + _GEO_BLOCK_SECONDS
        except MarketDataError as exc:
            last_error = exc

    if df is None:
        raise last_error or MarketDataError(f"All providers failed for {pair.pair}")

    if len(df) < 60:
        raise MarketDataError(
            f"Insufficient candle history for {active_pair.pair} ({len(df)} bars; need at least 60)."
        )

    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"]).tail(350).reset_index(drop=True)
    now_utc = datetime.now(timezone.utc)
    latest_ts = df["timestamp"].iloc[-1].to_pydatetime()
    is_stale, stale_reason = _evaluate_staleness(latest_ts, now_utc, timeframe, active_pair)

    series = MarketSeries(
        pair=active_pair,
        timeframe=timeframe,
        df=df,
        fetched_at_utc=now_utc,
        latest_candle_utc=latest_ts,
        is_stale=is_stale,
        stale_reason=stale_reason,
    )
    if use_cache:
        with _CACHE_LOCK:
            _CACHE[cache_key] = (time.monotonic(), series)
    return series

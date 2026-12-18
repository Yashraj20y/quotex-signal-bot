"""Configuration catalog for supported official real-market pairs, timeframes, and thresholds."""

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class PairConfig:
    """Metadata mapping a display trading pair to its official public market data source."""

    pair: str
    provider: str  # "yahoo", "binance", "bybit", or "kraken"
    symbol: str
    category: str  # "Forex", "Commodity", "Crypto"
    decimals: int = 5
    fallbacks: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class TimeframeConfig:
    """Mapping between UI minute/hour timeframe keys and provider query parameters."""

    code: str
    label: str
    unit: str  # "minute" or "hour"
    seconds: int
    yahoo_interval: str
    yahoo_range: str
    binance_interval: str
    binance_limit: int
    bybit_interval: str
    bybit_limit: int = 300
    kraken_interval: int = 1
    higher_tf: Optional[str] = None


PAIRS: Dict[str, PairConfig] = {
    "EUR/USD": PairConfig("EUR/USD", "yahoo", "EURUSD=X", "Forex", 5),
    "GBP/USD": PairConfig("GBP/USD", "yahoo", "GBPUSD=X", "Forex", 5),
    "USD/JPY": PairConfig("USD/JPY", "yahoo", "USDJPY=X", "Forex", 3),
    "AUD/USD": PairConfig("AUD/USD", "yahoo", "AUDUSD=X", "Forex", 5),
    "USD/CAD": PairConfig("USD/CAD", "yahoo", "USDCAD=X", "Forex", 5),
    "EUR/GBP": PairConfig("EUR/GBP", "yahoo", "EURGBP=X", "Forex", 5),
    "EUR/JPY": PairConfig("EUR/JPY", "yahoo", "EURJPY=X", "Forex", 3),
    "USD/CHF": PairConfig("USD/CHF", "yahoo", "USDCHF=X", "Forex", 5),
    "XAU/USD": PairConfig(
        "XAU/USD",
        "bybit",
        "XAUTUSDT",
        "Commodity",
        2,
        fallbacks=(("kraken", "PAXGUSD"), ("yahoo", "PAXG-USD"), ("binance", "PAXGUSDT")),
    ),
    "BTC/USD": PairConfig(
        "BTC/USD",
        "binance",
        "BTCUSDT",
        "Crypto",
        2,
        fallbacks=(("kraken", "XBTUSD"), ("yahoo", "BTC-USD")),
    ),
    "ETH/USD": PairConfig(
        "ETH/USD",
        "binance",
        "ETHUSDT",
        "Crypto",
        2,
        fallbacks=(("kraken", "ETHUSD"), ("yahoo", "ETH-USD")),
    ),
    "SOL/USD": PairConfig(
        "SOL/USD",
        "binance",
        "SOLUSDT",
        "Crypto",
        2,
        fallbacks=(("kraken", "SOLUSD"), ("yahoo", "SOL-USD")),
    ),
    "XRP/USD": PairConfig(
        "XRP/USD",
        "binance",
        "XRPUSDT",
        "Crypto",
        4,
        fallbacks=(("kraken", "XRPUSD"), ("yahoo", "XRP-USD")),
    ),
}


TIMEFRAMES: Dict[str, TimeframeConfig] = {
    "1m": TimeframeConfig("1m", "1 Minute", "minute", 60, "1m", "2d", "1m", 300, "1", 300, 1, "5m"),
    "3m": TimeframeConfig("3m", "3 Minutes", "minute", 180, "1m", "5d", "3m", 300, "3", 300, 1, "15m"),
    "5m": TimeframeConfig("5m", "5 Minutes", "minute", 300, "5m", "5d", "5m", 300, "5", 300, 5, "15m"),
    "15m": TimeframeConfig("15m", "15 Minutes", "minute", 900, "15m", "5d", "15m", 300, "15", 300, 15, "1h"),
    "30m": TimeframeConfig("30m", "30 Minutes", "minute", 1800, "30m", "5d", "30m", 300, "30", 300, 30, "4h"),
    "1h": TimeframeConfig("1h", "1 Hour", "hour", 3600, "1h", "1mo", "1h", 300, "60", 300, 60, "4h"),
    "4h": TimeframeConfig("4h", "4 Hours", "hour", 14400, "4h", "3mo", "4h", 300, "240", 300, 240, None),
}


STRATEGY_MODES: Dict[str, Dict[str, float]] = {
    "reversion": {
        "min_confidence": 65.0,
        "min_margin": 25.0,
        "min_bb_width_pct": 0.020,
    },
    "balanced": {
        "min_confidence": 58.0,
        "min_margin": 16.0,
        "min_bb_width_pct": 0.018,
    },
    "strict": {
        "min_confidence": 70.0,
        "min_margin": 24.0,
        "min_bb_width_pct": 0.025,
    },
    "sniper": {
        "min_confidence": 66.0,
        "min_margin": 20.0,
        "min_bb_width_pct": 0.020,
    },
    "bb_fractal": {
        "min_confidence": 60.0,
        "min_margin": 16.0,
        "min_bb_width_pct": 0.015,
    },
}

"""Optional Telegram signal alert sender (disabled unless configured)."""

from __future__ import annotations

import os
from typing import Optional

import requests

from app.signal_engine import SignalAnalysis


def send_telegram_alert(
    analysis: SignalAnalysis,
    bot_token: Optional[str] = None,
    chat_id: Optional[str] = None,
    timeout: float = 8.0,
) -> bool:
    """Send a formatted CALL/PUT alert to Telegram when credentials are configured."""
    token = (bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
    target_chat = (chat_id or os.getenv("TELEGRAM_CHAT_ID", "")).strip()
    if not token or not target_chat or analysis.signal == "WAIT":
        return False

    direction_icon = "UP / CALL" if analysis.signal == "CALL" else "DOWN / PUT"
    win_rate = (
        f"{analysis.backtest.win_rate_pct}%"
        if analysis.backtest.win_rate_pct is not None
        else "N/A"
    )
    text = (
        f"Quotex Signal Scanner\n"
        f"Pair: {analysis.pair} ({analysis.timeframe})\n"
        f"Signal: {direction_icon}\n"
        f"Confidence: {analysis.confidence}%\n"
        f"Entry Price: {analysis.entry_price}\n"
        f"Suggested Expiry: {analysis.suggested_expiry}\n"
        f"Backtest Win Rate (recent): {win_rate}\n"
        f"Reason: {analysis.summary_reason}"
    )
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(
        url,
        json={"chat_id": target_chat, "text": text},
        timeout=timeout,
    )
    return resp.status_code == 200

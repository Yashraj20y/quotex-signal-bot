# Quotex Real-Market Signal Scanner Bot

Yeh ek **read-only technical signal scanner bot** hai jo **real market feeds** (Yahoo Finance Forex/Gold + Binance Crypto) ko scan karke **CALL (UP) / PUT (DOWN) / WAIT** signals, confidence percentage, aur recent historical backtest win-rate dikhata hai.

## Important Safety & Accuracy Notes

- **No Quotex Login / No Auto-Trade:** Yeh bot aapke Quotex account me login nahi karta aur na hi trade place karta hai (Terms of Service aur account-ban risk se bachne ke liye).
- **Real Market vs Quotex OTC:** Yeh scanner sirf **real live markets** (`EUR/USD`, `GBP/USD`, `XAU/USD`, `BTC/USD`, etc.) analyze karta hai. Quotex **OTC** charts broker ke internal synthetic charts hote hain, isliye un par real market signals apply nahi hote.
- **No 100% Guarantee:** Koi bhi technical indicator 100% correct signal guarantee nahi karta. Sideways/choppy markets me bot automatically `WAIT` signal dikhata hai taaki galat entries avoid ho sakein.

## Features

- **1-Click Market Scan (`Scan Market Now`):** Forex, Gold aur Crypto pairs ko concurrently scan karta hai.
- **Multi-Indicator Confluence (Non-Repainting):**
  - EMA (9 / 21 / 50) Trend Stack
  - RSI (14) Momentum & Exhaustion Guard
  - MACD (12, 26, 9) Crossovers & Histogram
  - Stochastic (14, 3, 3) Confirmation
  - Bollinger Bands (20, 2) Zone & Chop/Volatility Filter
  - Candlestick Patterns (Engulfing, Pin Bar, Momentum)
- **Interactive Web Dashboard (`Flask`):** Live candlestick chart + EMA/Bollinger/RSI plot + indicator vote breakdown + recent bar backtest stats + Auto-Scan timer + optional sound chime.
- **Terminal CLI & Watcher:** Quick scan aur optional Telegram alerts (`TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID`).

## Quick Start

```powershell
cd C:\Users\ADMIN\.gemini\antigravity\scratch\quotex-signal-bot
pip install -r requirements.txt

# 1. Web Dashboard start karne ke liye:
python bot.py web --port 5050

# 2. Terminal me ek baar scan karne ke liye:
python bot.py scan --timeframe 1m --mode balanced

# 3. Continuous watch mode:
python bot.py watch --timeframe 5m --interval 60
```

## Optional Telegram Alerts

PowerShell me environment variables set karke `--notify` flag use karein:

```powershell
$env:TELEGRAM_BOT_TOKEN="your_bot_token"
$env:TELEGRAM_CHAT_ID="your_chat_id"
python bot.py watch --timeframe 1m --interval 60 --notify
```

## Dashboard Password Protection

Local `.env` file me `DASHBOARD_PASSWORD` set karne par web dashboard password-protected ho jata hai (`.env` file `.gitignore` me hai, isliye password GitHub par upload nahi hota):

```powershell
# PowerShell me .env setup:
Copy-Item .env.example .env
# Phir .env me DASHBOARD_PASSWORD=yash10 set karein
```

## Android Termux Setup

```bash
git clone https://github.com/Yashraj20y/quotex-signal-bot.git
cd quotex-signal-bot
echo "DASHBOARD_PASSWORD=yash10" > .env
bash termux_setup.sh
```

## Run Tests

```powershell
python -m unittest discover -s tests -v
```

#!/usr/bin/env bash
set -euo pipefail

echo "=== Quotex Real-Market Signal Scanner: Termux Setup ==="

pkg update -y
pkg upgrade -y
pkg install -y git python

# Try Termux prebuilt scientific packages first to avoid slow ARM wheel compilation.
if pkg install -y tur-repo python-numpy python-pandas; then
  echo "Installed prebuilt python-numpy and python-pandas from Termux packages."
  pip install --no-cache-dir Flask requests rich
else
  echo "Prebuilt pandas unavailable; installing build dependencies and requirements.txt..."
  pkg install -y clang make libopenblas
  pip install --no-cache-dir -r requirements.txt
fi

python -c "import flask, pandas, numpy, requests, rich; print('All dependencies verified!')"

echo ""
echo "Setup complete! Run one of these commands:"
echo "  1) Web Dashboard (open http://127.0.0.1:5050 in mobile Chrome):"
echo "     python bot.py web --host 127.0.0.1 --port 5050"
echo "  2) Quick Gold 5m Reversion Scan:"
echo "     python bot.py scan --pair XAU/USD --timeframe 5m --mode reversion"

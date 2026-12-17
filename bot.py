"""CLI and web server entrypoint for the Quotex-style Real-Market Signal Scanner Bot."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
import time
from typing import List, Optional

from rich.console import Console
from rich.table import Table

from app.config import PAIRS, STRATEGY_MODES, TIMEFRAMES
from app.market_data import MarketDataError, fetch_market_series
from app.notifier import send_telegram_alert
from app.signal_engine import SignalAnalysis, analyze_market_series
from app.web import create_app


console = Console()


def scan_pairs(
    pair_names: List[str],
    timeframe: str = "1m",
    mode: str = "balanced",
    expiry: int = 1,
    notify: bool = False,
    htf_sync: bool = True,
) -> List[SignalAnalysis]:
    """Scan one or more pairs concurrently and return sorted SignalAnalysis items."""
    results: List[SignalAnalysis] = []
    higher_tf = TIMEFRAMES[timeframe].higher_tf if htf_sync else None

    def _run(pair_name: str) -> SignalAnalysis:
        series = fetch_market_series(pair_name, timeframe, use_cache=False)
        htf_series = None
        if higher_tf:
            try:
                htf_series = fetch_market_series(pair_name, higher_tf, use_cache=True)
            except MarketDataError:
                htf_series = None
        analysis = analyze_market_series(series, mode=mode, expiry_candles=expiry, htf_series=htf_series)
        if notify and analysis.signal in ("CALL", "PUT"):
            send_telegram_alert(analysis)
        return analysis

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(_run, p): p for p in pair_names}
        for fut in as_completed(futures):
            pair_name = futures[fut]
            try:
                results.append(fut.result())
            except MarketDataError as exc:
                console.print(f"[yellow]Warning ({pair_name}):[/yellow] {exc}")
            except Exception as exc:
                console.print(f"[red]Error ({pair_name}):[/red] {exc}")

    rank = {"CALL": 0, "PUT": 0, "WAIT": 1}
    results.sort(key=lambda r: (rank.get(r.signal, 2), r.is_stale, -r.confidence, r.pair))
    return results


def render_terminal_table(results: List[SignalAnalysis], timeframe: str, mode: str) -> None:
    """Print scan results cleanly using Rich table formatting."""
    table = Table(
        title=f"Quotex Real-Market Signal Scanner | TF: {timeframe} | Mode: {mode.upper()}",
        show_lines=True,
    )
    table.add_column("Pair", style="bold cyan")
    table.add_column("Cat", style="dim")
    table.add_column("Live Price", justify="right")
    table.add_column("Signal", justify="center")
    table.add_column("Conf %", justify="right")
    table.add_column("Hist Win%", justify="right")
    table.add_column("Reason / Notes")

    for r in results:
        if r.signal == "CALL":
            sig_txt = "[bold green]CALL ▲[/bold green]"
        elif r.signal == "PUT":
            sig_txt = "[bold red]PUT ▼[/bold red]"
        else:
            sig_txt = "[yellow]WAIT[/yellow]"

        bt = f"{r.backtest.win_rate_pct}% ({r.backtest.wins}/{r.backtest.losses})" if r.backtest.win_rate_pct is not None else "N/A"
        table.add_row(
            r.pair,
            r.category,
            f"{r.live_price:.{r.decimals}f}",
            sig_txt,
            f"{r.confidence:.1f}%",
            bt,
            r.summary_reason,
        )

    console.print(table)
    console.print(
        "[dim]Note: Read-only real market analysis (Yahoo Finance, Binance & Bybit). "
        "Does NOT connect to Quotex or guarantee future outcomes.[/dim]"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Quotex-style Real-Market Signal Scanner Bot")
    sub = parser.add_subparsers(dest="command")

    p_web = sub.add_parser("web", help="Launch interactive web dashboard")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=5050)

    for cmd_name in ("scan", "watch"):
        p_cmd = sub.add_parser(cmd_name, help=f"{cmd_name.title()} market pairs in terminal")
        p_cmd.add_argument("--pair", default="ALL", help="Specific pair like EUR/USD or ALL")
        p_cmd.add_argument("--timeframe", default="1m", choices=list(TIMEFRAMES.keys()))
        p_cmd.add_argument("--mode", default="balanced", choices=list(STRATEGY_MODES.keys()))
        p_cmd.add_argument("--expiry", type=int, default=1, choices=[1, 2, 3])
        p_cmd.add_argument("--notify", action="store_true", help="Send Telegram alerts if env vars are set")
        if cmd_name == "watch":
            p_cmd.add_argument("--interval", type=int, default=60, help="Seconds between scans")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command or "web"

    if cmd == "web":
        host = getattr(args, "host", "127.0.0.1")
        port = getattr(args, "port", 5050)
        console.print(f"[bold green]Starting Signal Scanner Web Dashboard at http://{host}:{port}[/bold green]")
        app = create_app()
        app.run(host=host, port=port, debug=False, use_reloader=False)
        return 0

    pair_arg = args.pair.strip()
    if pair_arg.upper() == "ALL":
        target_pairs = list(PAIRS.keys())
    elif pair_arg in PAIRS:
        target_pairs = [pair_arg]
    else:
        console.print(f"[red]Unsupported pair '{pair_arg}'. Choose from: {', '.join(PAIRS.keys())}[/red]")
        return 1

    if cmd == "scan":
        results = scan_pairs(target_pairs, args.timeframe, args.mode, args.expiry, args.notify)
        render_terminal_table(results, args.timeframe, args.mode)
        return 0

    if cmd == "watch":
        console.print(f"[cyan]Watching {len(target_pairs)} pair(s) every {args.interval}s (Ctrl+C to stop)...[/cyan]")
        try:
            while True:
                results = scan_pairs(target_pairs, args.timeframe, args.mode, args.expiry, args.notify)
                render_terminal_table(results, args.timeframe, args.mode)
                time.sleep(max(10, args.interval))
        except KeyboardInterrupt:
            console.print("\n[yellow]Watcher stopped.[/yellow]")
            return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())

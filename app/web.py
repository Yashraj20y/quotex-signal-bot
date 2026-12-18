"""Flask web application and REST API for the Quotex-style real-market signal scanner."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
import hmac
import os
from pathlib import Path
import secrets
from typing import Any, Callable, Dict, List, Optional

from flask import Flask, jsonify, redirect, render_template, request, session, url_for

from app.config import PAIRS, STRATEGY_MODES, TIMEFRAMES
from app.market_data import MarketDataError, MarketSeries, _resample_ohlcv, fetch_market_series
from app.notifier import send_telegram_alert
from app.signal_engine import analyze_market_series, parse_target_hhmm


FetcherFn = Callable[[str, str, bool], MarketSeries]
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _read_dotenv(env_path: Path) -> Dict[str, str]:
    """Parse simple KEY=VALUE lines from a local .env file without overwriting process env."""
    values: Dict[str, str] = {}
    if not env_path.is_file():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        values[key.strip()] = val.strip().strip('"').strip("'")
    return values


def _default_fetcher(pair_name: str, timeframe_code: str, use_cache: bool) -> MarketSeries:
    return fetch_market_series(pair_name, timeframe_code, use_cache=use_cache)


def create_app(
    fetcher: Optional[FetcherFn] = None,
    dashboard_password: Optional[str] = None,
) -> Flask:
    """Create and configure the Flask signal scanner dashboard app."""
    app = Flask(__name__, template_folder="templates")
    dotenv = _read_dotenv(_PROJECT_ROOT / ".env")

    secret_key = (
        os.getenv("FLASK_SECRET_KEY")
        or dotenv.get("FLASK_SECRET_KEY")
        or secrets.token_hex(32)
    )
    app.secret_key = secret_key
    app.config.update(
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
    )

    if dashboard_password is not None:
        required_password = dashboard_password.strip()
    else:
        required_password = (
            os.getenv("DASHBOARD_PASSWORD")
            or dotenv.get("DASHBOARD_PASSWORD")
            or ""
        ).strip()

    auth_enabled = bool(required_password)
    data_fetcher = fetcher or _default_fetcher

    @app.before_request
    def _enforce_password():
        if not auth_enabled:
            return None
        if request.endpoint in ("login", "static"):
            return None
        if session.get("authenticated") is True:
            return None
        if request.path.startswith("/api/"):
            return jsonify({"error": "Authentication required. Please log in at /login."}), 401
        return redirect(url_for("login"))

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if not auth_enabled:
            return redirect(url_for("index"))
        error = None
        if request.method == "POST":
            candidate = request.form.get("password", "")
            if hmac.compare_digest(candidate, required_password):
                session["authenticated"] = True
                return redirect(url_for("index"))
            error = "Galat password. Dobara koshish karein."
            return render_template("login.html", error=error), 401
        return render_template("login.html", error=error)

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.get("/")
    def index() -> str:
        return render_template(
            "index.html",
            pairs=list(PAIRS.values()),
            minute_timeframes=[tf for tf in TIMEFRAMES.values() if tf.unit == "minute"],
            hour_timeframes=[tf for tf in TIMEFRAMES.values() if tf.unit == "hour"],
            modes=list(STRATEGY_MODES.keys()),
            auth_enabled=auth_enabled,
        )

    @app.get("/api/pairs")
    def api_pairs():
        return jsonify(
            {
                "pairs": [
                    {
                        "pair": p.pair,
                        "category": p.category,
                        "provider": p.provider,
                        "symbol": p.symbol,
                        "decimals": p.decimals,
                    }
                    for p in PAIRS.values()
                ],
                "timeframes": [
                    {
                        "code": tf.code,
                        "label": tf.label,
                        "unit": tf.unit,
                        "seconds": tf.seconds,
                        "higher_tf": tf.higher_tf,
                    }
                    for tf in TIMEFRAMES.values()
                ],
                "modes": list(STRATEGY_MODES.keys()),
            }
        )

    @app.get("/api/scan")
    def api_scan():
        pair_param = request.args.get("pair", "ALL").strip()
        timeframe = request.args.get("timeframe", "1m").strip()
        mode = request.args.get("mode", "balanced").strip().lower()
        fresh = request.args.get("fresh", "0").strip() == "1"
        notify = request.args.get("notify", "0").strip() == "1"
        htf_sync = request.args.get("htf_sync", "1").strip() == "1"
        target_time = request.args.get("target_time", "").strip() or None

        try:
            expiry = int(request.args.get("expiry", "1"))
            tz_offset = int(request.args.get("tz_offset", "0"))
        except ValueError:
            return jsonify({"error": "expiry and tz_offset must be integers"}), 400

        if target_time is not None:
            try:
                parse_target_hhmm(target_time)
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400

        if timeframe not in TIMEFRAMES:
            return jsonify({"error": f"Unsupported timeframe: {timeframe}"}), 400
        if mode not in STRATEGY_MODES:
            return jsonify({"error": f"Unsupported mode: {mode}"}), 400
        if expiry not in (1, 2, 3):
            return jsonify({"error": "expiry must be 1, 2, or 3"}), 400

        if pair_param.upper() == "ALL" or not pair_param:
            target_pairs = list(PAIRS.keys())
        elif "OTC" in pair_param.upper():
            return jsonify(
                {
                    "error": f"Unofficial OTC pair '{pair_param}' is blocked; only official public market pairs are supported."
                }
            ), 400
        elif pair_param in PAIRS:
            target_pairs = [pair_param]
        else:
            return jsonify({"error": f"Unsupported pair: {pair_param}"}), 400

        results: List[Dict[str, Any]] = []
        errors: List[Dict[str, str]] = []
        higher_tf = TIMEFRAMES[timeframe].higher_tf if htf_sync else None

        def _scan_one(pair_name: str, htf_future=None) -> Dict[str, Any]:
            series = data_fetcher(pair_name, timeframe, not fresh)
            htf_series: Optional[MarketSeries] = None
            if htf_future is not None:
                try:
                    htf_series = htf_future.result()
                except Exception:
                    htf_series = None
            elif higher_tf:
                if timeframe == "1m" and higher_tf == "5m" and len(series.df) >= 280:
                    htf_df = _resample_ohlcv(series.df, "5min")
                    if len(htf_df) >= 55:
                        htf_series = replace(series, timeframe=TIMEFRAMES["5m"], df=htf_df)
                if htf_series is None:
                    try:
                        htf_series = data_fetcher(pair_name, higher_tf, True)
                    except Exception:
                        htf_series = None
            analysis = analyze_market_series(
                series,
                mode=mode,
                expiry_candles=expiry,
                htf_series=htf_series,
                target_time_hhmm=target_time,
                tz_offset_minutes=tz_offset,
            )
            if notify and analysis.signal in ("CALL", "PUT"):
                send_telegram_alert(analysis)
            return analysis.to_dict()

        if len(target_pairs) == 1:
            try:
                if higher_tf:
                    with ThreadPoolExecutor(max_workers=2) as pair_pool:
                        htf_fut = pair_pool.submit(data_fetcher, target_pairs[0], higher_tf, True)
                        results.append(_scan_one(target_pairs[0], htf_fut))
                else:
                    results.append(_scan_one(target_pairs[0]))
            except (MarketDataError, ValueError) as exc:
                errors.append({"pair": target_pairs[0], "error": str(exc)})
            except Exception as exc:  # pragma: no cover - defensive runtime guard
                errors.append({"pair": target_pairs[0], "error": f"Unexpected scan error: {exc}"})
        else:
            use_local_htf = timeframe == "1m" and higher_tf == "5m"
            with ThreadPoolExecutor(max_workers=20) as pool:
                htf_futures = (
                    {p: pool.submit(data_fetcher, p, higher_tf, True) for p in target_pairs}
                    if (higher_tf and not use_local_htf)
                    else {}
                )
                futures = {pool.submit(_scan_one, p, htf_futures.get(p)): p for p in target_pairs}
                for fut in as_completed(futures):
                    pair_name = futures[fut]
                    try:
                        results.append(fut.result())
                    except (MarketDataError, ValueError) as exc:
                        errors.append({"pair": pair_name, "error": str(exc)})
                    except Exception as exc:  # pragma: no cover - defensive runtime guard
                        errors.append({"pair": pair_name, "error": f"Unexpected scan error: {exc}"})

        rank = {"CALL": 0, "PUT": 0, "WAIT": 1}
        grade_rank = {"GRADE A+": 0, "GRADE A": 1, "GRADE B": 2, "LOW EDGE": 3, "WAIT": 4}
        results.sort(
            key=lambda r: (
                rank.get(r["signal"], 2),
                r["is_stale"],
                grade_rank.get(r.get("signal_grade", "WAIT"), 4),
                -r["confidence"],
                r["pair"],
            )
        )

        return jsonify(
            {
                "scanned_at_utc": datetime.now(timezone.utc).isoformat(),
                "timeframe": timeframe,
                "mode": mode,
                "expiry": expiry,
                "htf_sync": htf_sync,
                "target_time": target_time,
                "results": results,
                "errors": errors,
            }
        )

    return app

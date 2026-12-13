"""
Fast Batch Live Quote Feed & Intraday-to-Daily Alignment for highflyer_v1.
- Fetches real-time quotes for all ~302 stocks (CSI 300 + 9 watchlist stocks)
  in < 0.8s via chunked Tencent Finance batch API (`qt.gtimg.cn`).
- Self-calibrates STAR-board (`688`) shares vs hands volume units against turnover.
- Proportionally scales partial-day intraday volume/turnover to full 240-min daily
  equivalents during trading hours so the daily GRU model sees undistorted volume ratios.
"""

from datetime import datetime
from typing import Dict, List, Optional, Tuple
import urllib.request

import numpy as np
import pandas as pd

from core.data_feed import (
    UNIVERSE_CACHE_DIR,
    WATCHLIST_CACHE_DIR,
    attach_limit_flags,
    fetch_universe_constituents,
    get_market_prefix,
    load_stock_daily,
)
from core.watchlist import load_watchlist


def _elapsed_trading_minutes(now: Optional[datetime] = None) -> int:
    """Return elapsed A-share continuous trading minutes in [1, 240] for volume scaling."""
    now = now or datetime.now()
    hm = now.hour * 60 + now.minute
    if hm <= 9 * 60 + 30:
        return 1
    if hm < 11 * 60 + 30:
        return max(1, hm - (9 * 60 + 30))
    if hm < 13 * 60:
        return 120
    if hm < 15 * 60:
        return max(121, 120 + (hm - 13 * 60))
    return 240


def fetch_batch_live_quotes(codes: List[str], chunk_size: int = 60, timeout: float = 4.0) -> Dict[str, Dict]:
    """Fetch real-time quotes for hundreds of A-share codes in sub-second batch requests."""
    quotes: Dict[str, Dict] = {}
    clean_codes = [str(c).strip().zfill(6) for c in codes]

    for i in range(0, len(clean_codes), chunk_size):
        chunk = clean_codes[i : i + chunk_size]
        query_syms = [f"{get_market_prefix(c)}{c}" for c in chunk]
        url = "http://qt.gtimg.cn/q=" + ",".join(query_syms)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("gbk", errors="ignore")
            for line in raw.strip().split("\n"):
                parts = line.split("~")
                if len(parts) < 38:
                    continue
                code = str(parts[2]).strip().zfill(6)
                name = str(parts[1]).strip()
                try:
                    price = float(parts[3])
                    prev_close = float(parts[4])
                    open_p = float(parts[5])
                    raw_vol = float(parts[6])
                    high_p = float(parts[33])
                    low_p = float(parts[34])
                    raw_amt_wan = float(parts[37])  # 万元
                    raw_time = str(parts[30]).strip()
                except Exception:
                    continue

                if price <= 0 or open_p <= 0:
                    continue

                turnover_yuan = max(0.0, raw_amt_wan * 10_000.0)
                # Self-calibrate volume unit (Tencent returns shares for 688xxx STAR board, hands for others)
                vol_hands = raw_vol
                if turnover_yuan > 0 and price > 0 and raw_vol > 0:
                    err_shares = abs(raw_vol * price - turnover_yuan)
                    err_hands = abs(raw_vol * 100.0 * price - turnover_yuan)
                    if err_shares < err_hands:
                        vol_hands = raw_vol / 100.0

                q_date = (
                    f"{raw_time[0:4]}-{raw_time[4:6]}-{raw_time[6:8]}"
                    if len(raw_time) >= 8 and raw_time[:8].isdigit()
                    else datetime.now().strftime("%Y-%m-%d")
                )
                q_time = (
                    f"{raw_time[8:10]}:{raw_time[10:12]}:{raw_time[12:14]}"
                    if len(raw_time) >= 14 and raw_time[:14].isdigit()
                    else datetime.now().strftime("%H:%M:%S")
                )
                pct_chg = ((price - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

                quotes[code] = {
                    "code": code,
                    "name": name,
                    "date": q_date,
                    "time": q_time,
                    "open": open_p,
                    "high": max(high_p, price, open_p),
                    "low": min(low_p, price, open_p) if low_p > 0 else min(price, open_p),
                    "close": price,
                    "prev_close": prev_close,
                    "volume": vol_hands,
                    "turnover": turnover_yuan,
                    "pct_change": round(pct_chg, 2),
                }
        except Exception:
            continue
    return quotes


def load_universe_with_live(
    universe_index: str = "000300",
    min_bars: int = 50,
    scale_intraday_volume: bool = True,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str], Dict[str, Dict], str]:
    """
    Load historical daily bars (from 2025-01-01 for causal 60d warmup) + merge live batch quotes.
    Returns (panel_dfs, stock_names, live_quotes, active_market_date).
    """
    watchlist = load_watchlist()
    constituents = fetch_universe_constituents(universe_index)

    stock_entries: Dict[str, Tuple[str, str]] = {
        item["code"]: (item["name"], UNIVERSE_CACHE_DIR) for item in constituents
    }
    for w in watchlist:
        stock_entries[w["code"]] = (w["name"], WATCHLIST_CACHE_DIR)

    all_codes = sorted(stock_entries.keys())
    live_quotes = fetch_batch_live_quotes(all_codes)

    now = datetime.now()
    elapsed_min = _elapsed_trading_minutes(now)
    vol_scale = (240.0 / elapsed_min) if (scale_intraday_volume and elapsed_min < 240) else 1.0

    panel: Dict[str, pd.DataFrame] = {}
    names: Dict[str, str] = {}
    latest_dates: List[str] = []

    for code in all_codes:
        name, cache_dir = stock_entries[code]
        df = load_stock_daily(code=code, start_date="2025-01-01", cache_dir=cache_dir, min_bars=min_bars)
        if df is None or len(df) < min_bars:
            continue
        names[code] = name

        q = live_quotes.get(code)
        if q is not None and q.get("close", 0) > 0:
            q_dt = pd.to_datetime(q["date"])
            last_dt = pd.to_datetime(df["date"].iloc[-1])
            q_vol = q["volume"] * vol_scale
            q_amt = q["turnover"] * vol_scale

            if q_dt > last_dt:
                new_row = pd.DataFrame([{
                    "date": q_dt,
                    "open": q["open"],
                    "high": q["high"],
                    "low": q["low"],
                    "close": q["close"],
                    "volume": q_vol,
                    "turnover": q_amt,
                    "pct_change": q["pct_change"],
                }])
                df = pd.concat([df, new_row], ignore_index=True)
            elif q_dt == last_dt:
                idx = df.index[-1]
                df.loc[idx, "open"] = q["open"]
                df.loc[idx, "high"] = max(float(df.loc[idx, "high"]), q["high"])
                df.loc[idx, "low"] = min(float(df.loc[idx, "low"]), q["low"])
                df.loc[idx, "close"] = q["close"]
                if q["volume"] > 0:
                    df.loc[idx, "volume"] = q_vol
                if q["turnover"] > 0:
                    df.loc[idx, "turnover"] = q_amt
                df.loc[idx, "pct_change"] = q["pct_change"]
            df = attach_limit_flags(df, code)

        panel[code] = df
        latest_dates.append(str(df["date"].iloc[-1])[:10])

    active_date = pd.Series(latest_dates).mode().iloc[0] if latest_dates else datetime.now().strftime("%Y-%m-%d")
    return panel, names, live_quotes, active_date

"""
Pure-Data A-Share Daily OHLCV & Index Universe Loader (highflyer_v1).
- Fetches CSI 300 / CSI 500 constituent lists via AkShare (with local JSON cache).
- Downloads forward-adjusted (前复权, qfq) daily OHLCV bars via EastMoney K-line API
  (primary, fast) with AkShare fallback, using ThreadPoolExecutor and local CSV cache.
- Strictly separates watchlist stocks (for double-OOS evaluation) from training universe.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import os
import time
from typing import Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
UNIVERSE_CACHE_DIR = os.path.join(CACHE_DIR, "universe")
WATCHLIST_CACHE_DIR = os.path.join(CACHE_DIR, "watchlist")
os.makedirs(UNIVERSE_CACHE_DIR, exist_ok=True)
os.makedirs(WATCHLIST_CACHE_DIR, exist_ok=True)

SHARED_CACHE_DIRS = [
    os.path.join(PARENT_DIR, "mean_revert", "data", "cache"),
    os.path.join(PARENT_DIR, "swing_daily", "data", "cache"),
]


def get_market_prefix(code: str) -> str:
    clean = "".join(filter(str.isdigit, str(code)))
    if clean.startswith(("6", "5", "9")):
        return "sh"
    if clean.startswith(("0", "3", "1", "2")):
        return "sz"
    if clean.startswith(("8", "4", "92")):
        return "bj"
    return "sh"


def get_secid(code: str) -> str:
    clean = "".join(filter(str.isdigit, str(code)))
    market_id = "1" if get_market_prefix(clean) == "sh" else "0"
    return f"{market_id}.{clean}"


def get_daily_limit_pct(code: str) -> float:
    """Buffered price limit threshold: 10% Main, 20% STAR(688)/ChiNext(300), 30% BSE."""
    clean = "".join(filter(str.isdigit, str(code)))
    if clean.startswith(("300", "301", "688", "689")):
        return 19.5
    if clean.startswith(("8", "4", "92")):
        return 29.5
    return 9.8


def attach_limit_flags(df: pd.DataFrame, code: str) -> pd.DataFrame:
    out = df.copy()
    if "pct_change" not in out.columns or out["pct_change"].isna().all():
        out["pct_change"] = out["close"].pct_change().fillna(0.0) * 100.0
    lim = get_daily_limit_pct(code)
    out["is_limit_up"] = out["pct_change"] >= lim
    out["is_limit_down"] = out["pct_change"] <= -lim
    return out


def fetch_from_eastmoney(
    code: str,
    start_date: str = "2018-01-01",
    end_date: str = "2030-01-01",
    timeout: float = 6.0,
) -> Optional[pd.DataFrame]:
    try:
        clean = "".join(filter(str.isdigit, str(code)))
        secid = get_secid(clean)
        url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
        params = {
            "secid": secid,
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
            "klt": "101",
            "fqt": "1",
            "beg": start_date.replace("-", ""),
            "end": end_date.replace("-", ""),
            "ut": "fa5fd1943c7b386f172d6893dbfba10b",
            "_": int(time.time() * 1000),
        }
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "https://quote.eastmoney.com/",
        }
        resp = requests.get(url, params=params, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            return None
        payload = resp.json()
        klines = ((payload or {}).get("data") or {}).get("klines")
        if not klines:
            return None

        rows = []
        for line in klines:
            parts = line.split(",")
            rows.append({
                "date": parts[0],
                "open": float(parts[1]),
                "close": float(parts[2]),
                "high": float(parts[3]),
                "low": float(parts[4]),
                "volume": float(parts[5]),
                "turnover": float(parts[6]),
                "pct_change": float(parts[8]) if len(parts) > 8 else 0.0,
            })
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        # Filter invalid non-positive prices
        df = df[(df["close"] > 0) & (df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0)].reset_index(drop=True)
        name = ((payload or {}).get("data") or {}).get("name") or clean
        df.attrs["stock_name"] = str(name).strip()
        df.attrs["stock_code"] = clean
        return df
    except Exception:
        return None


def fetch_from_akshare(
    code: str,
    start_date: str = "2018-01-01",
    end_date: str = "2030-01-01",
) -> Optional[pd.DataFrame]:
    try:
        import akshare as ak
        clean = "".join(filter(str.isdigit, str(code)))
        df = ak.stock_zh_a_hist(
            symbol=clean,
            period="daily",
            start_date=start_date.replace("-", ""),
            end_date=end_date.replace("-", ""),
            adjust="qfq",
        )
        if df is None or df.empty:
            return None
        col_rename = {
            "日期": "date",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "turnover",
            "涨跌幅": "pct_change",
        }
        df = df.rename(columns=col_rename)
        df["date"] = pd.to_datetime(df["date"])
        cols = ["date", "open", "high", "low", "close", "volume", "turnover", "pct_change"]
        df = df[cols].drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        df = df[(df["close"] > 0) & (df["open"] > 0)].reset_index(drop=True)
        df.attrs["stock_code"] = clean
        return df
    except Exception:
        return None


def _read_cached_csv(path: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
        if df.empty or "date" not in df.columns:
            return None
        df["date"] = pd.to_datetime(df["date"])
        df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        sub = df[(df["date"] >= pd.to_datetime(start_date)) & (df["date"] <= pd.to_datetime(end_date))].reset_index(drop=True)
        if len(sub) < 10:
            return None
        return sub
    except Exception:
        return None


def load_stock_daily(
    code: str,
    start_date: str = "2018-01-01",
    end_date: Optional[str] = None,
    cache_dir: str = WATCHLIST_CACHE_DIR,
    force_refresh: bool = False,
    min_bars: int = 15,
) -> Optional[pd.DataFrame]:
    """Load daily OHLCV for one A-share stock with local cache + network refresh."""
    clean = "".join(filter(str.isdigit, str(code)))
    if not end_date:
        end_date = datetime.now().strftime("%Y-%m-%d")

    cache_path = os.path.join(cache_dir, f"{clean}_daily.csv")
    if not force_refresh and os.path.exists(cache_path):
        mtime_age_hours = (time.time() - os.path.getmtime(cache_path)) / 3600.0
        cached = _read_cached_csv(cache_path, start_date, end_date)
        if cached is not None and len(cached) >= min_bars:
            # Reuse cache if modified within 18 hours or already covers up to recent trading days
            max_dt = cached["date"].max()
            min_dt = cached["date"].min()
            covers_start = min_dt <= pd.to_datetime(start_date) + pd.Timedelta(days=60)
            is_fresh = mtime_age_hours < 18.0 or max_dt >= pd.to_datetime(end_date) - pd.Timedelta(days=5)
            if is_fresh and (covers_start or len(cached) > 200):
                cached.attrs["stock_code"] = clean
                return attach_limit_flags(cached, clean)

    df = fetch_from_eastmoney(clean, start_date=start_date, end_date=end_date)
    if df is None or len(df) < min_bars:
        df = fetch_from_akshare(clean, start_date=start_date, end_date=end_date)

    if df is not None and len(df) >= min_bars:
        try:
            df.to_csv(cache_path, index=False)
        except Exception:
            pass
        return attach_limit_flags(df, clean)

    # Fallback to local cache even if stale, or shared caches in workspace
    for fallback_path in [cache_path] + [os.path.join(d, f"{clean}_daily.csv") for d in SHARED_CACHE_DIRS]:
        cached = _read_cached_csv(fallback_path, start_date, end_date)
        if cached is not None and len(cached) >= min_bars:
            cached.attrs["stock_code"] = clean
            return attach_limit_flags(cached, clean)
    return None


def fetch_universe_constituents(universe_index: str = "000300", force_refresh: bool = False) -> List[Dict[str, str]]:
    """Fetch CSI 300 ('000300'), CSI 500 ('000905'), or CSI 800 ('csi800') stock codes."""
    cache_file = os.path.join(DATA_DIR, f"universe_{universe_index}.json")
    if not force_refresh and os.path.exists(cache_file):
        age_days = (time.time() - os.path.getmtime(cache_file)) / 86400.0
        if age_days < 7.0:
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list) and len(data) >= 50:
                    return data
            except Exception:
                pass

    import akshare as ak
    symbols = ["000300", "000905"] if universe_index.lower() in ("csi800", "000906", "all") else [universe_index]
    seen = {}
    for sym in symbols:
        df = ak.index_stock_cons_csindex(symbol=sym)
        if df is not None and not df.empty:
            for _, row in df.iterrows():
                code = str(row.get("成分券代码", "")).strip().zfill(6)
                name = str(row.get("成分券名称", code)).strip()
                if len(code) == 6 and code.isdigit() and code not in seen:
                    seen[code] = {"code": code, "name": name, "index": sym}

    result = list(seen.values())
    if result:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    return result


def load_universe_panel(
    universe_index: str = "000300",
    exclude_codes: Optional[List[str]] = None,
    start_date: str = "2018-01-01",
    end_date: Optional[str] = None,
    max_stocks: int = 300,
    min_bars: int = 120,
    max_workers: int = 8,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """Download/load daily OHLCV panel for training universe, excluding specified OOS stocks."""
    constituents = fetch_universe_constituents(universe_index)
    excl = {str(c).strip().zfill(6) for c in (exclude_codes or [])}
    targets = [item for item in constituents if item["code"] not in excl][:max_stocks]

    panel: Dict[str, pd.DataFrame] = {}
    names: Dict[str, str] = {}

    def _worker(item: Dict[str, str]):
        code = item["code"]
        df = load_stock_daily(
            code=code,
            start_date=start_date,
            end_date=end_date,
            cache_dir=UNIVERSE_CACHE_DIR,
            min_bars=min_bars,
        )
        return code, item["name"], df

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_worker, item) for item in targets]
        for fut in as_completed(futures):
            try:
                code, name, df = fut.result()
                if df is not None and len(df) >= min_bars:
                    panel[code] = df
                    names[code] = name
            except Exception:
                continue

    return panel, names

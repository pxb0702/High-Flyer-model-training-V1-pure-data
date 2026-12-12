"""
Pure-Data Feature Engineering & Leak-Free Cross-Sectional Sequence Dataset (highflyer_v1).
- Strictly pure OHLCV channels: zero manual trading indicator rules, zero fundamentals.
- Strictly causal rolling standardization (no future leakage).
- Zero-copy global tensor indexing for fast cross-sectional date-batched training.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch

PURE_FEATURE_NAMES: List[str] = [
    "ret_1d",           # 1. 1-day log return: log(C_t / C_{t-1})
    "ret_intraday",     # 2. Intraday body return: log(C_t / O_t)
    "gap_open",         # 3. Overnight gap: log(O_t / C_{t-1})
    "hl_range",         # 4. High-Low log amplitude: log(H_t / L_t)
    "upper_shadow",     # 5. Upper wick ratio: (H_t - max(O_t, C_t)) / C_t
    "lower_shadow",     # 6. Lower wick ratio: (min(O_t, C_t) - L_t) / C_t
    "clv",              # 7. Close location value in [L, H]: (2C - H - L) / (H - L + eps)
    "typ_dev",          # 8. Close deviation from typical price (H+L+C)/3
    "ret_3d",           # 9. 3-day log return
    "ret_5d",           # 10. 5-day log return
    "ret_10d",          # 11. 10-day log return
    "ret_20d",          # 12. 20-day log return
    "vol_chg_1d",       # 13. 1-day log volume change (unit-invariant)
    "vol_ratio_5d",     # 14. Volume relative to 5-day MA (log ratio, unit-invariant)
    "vol_ratio_20d",    # 15. Volume relative to 20-day MA (log ratio, unit-invariant)
    "amt_ratio_20d",    # 16. Turnover relative to 20-day MA (log ratio, unit-invariant)
    "d_vwap_ret",       # 17. Implied VWAP log change: log((Amt_t/Vol_t) / (Amt_{t-1}/Vol_{t-1}))
    "rv_5d",            # 18. 5-day realized volatility of ret_1d
    "rv_20d",           # 19. 20-day realized volatility of ret_1d
    "pv_corr_10d",      # 20. 10-day rolling corr(ret_1d, vol_chg_1d)
]

NUM_FEATURES = len(PURE_FEATURE_NAMES)


def compute_pure_ohlcv_features(
    df: pd.DataFrame,
    z_norm_window: int = 60,
    clip_z: float = 5.0,
) -> Tuple[np.ndarray, int]:
    """
    Transform raw daily OHLCV DataFrame into causal, scale-invariant pure-data features.
    Returns (features_float32 [T, F], first_valid_bar_idx).
    """
    eps = 1e-8
    o = df["open"].astype(float).clip(lower=eps)
    h = df["high"].astype(float).clip(lower=eps)
    l = df["low"].astype(float).clip(lower=eps)
    c = df["close"].astype(float).clip(lower=eps)
    v = df["volume"].astype(float).clip(lower=0.0)
    amt = df["turnover"].astype(float).clip(lower=0.0) if "turnover" in df.columns else (v * c)

    # Ensure H >= max(O, C) and L <= min(O, C) against minor data glitches
    h = np.maximum(h, np.maximum(o, c))
    l = np.minimum(l, np.minimum(o, c))

    ret_1d = np.log(c / c.shift(1).clip(lower=eps))
    ret_intraday = np.log(c / o)
    gap_open = np.log(o / c.shift(1).clip(lower=eps))
    hl_range = np.log(h / l.clip(lower=eps))
    upper_shadow = (h - np.maximum(o, c)) / (c + eps)
    lower_shadow = (np.minimum(o, c) - l) / (c + eps)
    clv = (2.0 * c - h - l) / (h - l + 1e-6)
    typ_price = (h + l + c) / 3.0
    typ_dev = np.log(c / (typ_price + eps))

    ret_3d = np.log(c / c.shift(3).clip(lower=eps))
    ret_5d = np.log(c / c.shift(5).clip(lower=eps))
    ret_10d = np.log(c / c.shift(10).clip(lower=eps))
    ret_20d = np.log(c / c.shift(20).clip(lower=eps))

    v_safe = v + 1.0
    amt_safe = amt + 1.0
    vol_chg_1d = np.log(v_safe / v_safe.shift(1).clip(lower=1.0))
    vol_ma5 = v_safe.rolling(5, min_periods=3).mean()
    vol_ma20 = v_safe.rolling(20, min_periods=10).mean()
    amt_ma20 = amt_safe.rolling(20, min_periods=10).mean()

    vol_ratio_5d = np.log(v_safe / (vol_ma5 + 1.0))
    vol_ratio_20d = np.log(v_safe / (vol_ma20 + 1.0))
    amt_ratio_20d = np.log(amt_safe / (amt_ma20 + 1.0))

    # Unit-invariant implied VWAP log change
    vwap_proxy = amt_safe / v_safe
    d_vwap_ret = np.log(vwap_proxy / vwap_proxy.shift(1).clip(lower=eps))

    rv_5d = ret_1d.rolling(5, min_periods=3).std()
    rv_20d = ret_1d.rolling(20, min_periods=10).std()
    pv_corr_10d = ret_1d.rolling(10, min_periods=6).corr(vol_chg_1d).fillna(0.0)

    raw_df = pd.DataFrame({
        "ret_1d": ret_1d,
        "ret_intraday": ret_intraday,
        "gap_open": gap_open,
        "hl_range": hl_range,
        "upper_shadow": upper_shadow,
        "lower_shadow": lower_shadow,
        "clv": clv,
        "typ_dev": typ_dev,
        "ret_3d": ret_3d,
        "ret_5d": ret_5d,
        "ret_10d": ret_10d,
        "ret_20d": ret_20d,
        "vol_chg_1d": vol_chg_1d,
        "vol_ratio_5d": vol_ratio_5d,
        "vol_ratio_20d": vol_ratio_20d,
        "amt_ratio_20d": amt_ratio_20d,
        "d_vwap_ret": d_vwap_ret,
        "rv_5d": rv_5d,
        "rv_20d": rv_20d,
        "pv_corr_10d": pv_corr_10d,
    })

    # Causal rolling z-score normalization (only uses past z_norm_window bars up to t)
    min_p = min(20, max(10, z_norm_window // 3))
    roll_mean = raw_df.rolling(z_norm_window, min_periods=min_p).mean()
    roll_std = raw_df.rolling(z_norm_window, min_periods=min_p).std().fillna(1.0)
    norm_df = (raw_df - roll_mean) / (roll_std + 1e-6)
    norm_df = norm_df.replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-clip_z, clip_z)

    first_valid = max(20, min_p)
    return norm_df.to_numpy(dtype=np.float32), first_valid


@dataclass
class UniverseSampleIndex:
    """Compact tensor storage + cross-sectional date metadata for zero-copy sequence sampling."""
    all_features: torch.Tensor        # [TotalBars, F] float32
    dates: np.ndarray                 # [N] datetime64[D] or str 'YYYY-MM-DD'
    codes: np.ndarray                 # [N] str stock codes
    global_end_pos: torch.Tensor      # [N] int64 index into all_features
    y_alpha: torch.Tensor             # [N] float32 standardized cross-sectional excess return
    y_excess_raw: torch.Tensor        # [N] float32 raw cross-sectional excess log return
    y_dir: torch.Tensor               # [N] float32 binary direction (1 if excess > 0 else 0)
    seq_len: int


def build_universe_dataset(
    panel: Dict[str, pd.DataFrame],
    seq_len: int = 30,
    horizon: int = 5,
    z_norm_window: int = 60,
    clip_z: float = 5.0,
) -> UniverseSampleIndex:
    """
    Build cross-sectionally labeled dataset from universe stock panel.
    Computes forward `horizon`-day log returns, cross-sectionally de-means & standardizes
    per trading date (market-neutral alpha target), with zero future leakage in features.
    """
    feat_chunks: List[torch.Tensor] = []
    sample_rows: List[Tuple[str, str, int, float]] = []

    offset = 0
    for code, df in sorted(panel.items()):
        if df is None or len(df) < seq_len + horizon + 25:
            continue
        feats, first_valid = compute_pure_ohlcv_features(df, z_norm_window=z_norm_window, clip_z=clip_z)
        closes = df["close"].astype(float).to_numpy()
        dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").to_numpy()

        feat_chunks.append(torch.from_numpy(feats))
        n_bars = len(df)
        start_t = max(first_valid + seq_len - 1, seq_len - 1)
        end_t = n_bars - horizon

        for t in range(start_t, end_t):
            c_now = closes[t]
            c_fut = closes[t + horizon]
            if c_now > 0 and c_fut > 0:
                fwd_ret = float(np.log(c_fut / c_now))
                # Sanity filter for extreme split/glitch artifacts
                if -0.8 <= fwd_ret <= 0.8:
                    sample_rows.append((dates[t], code, offset + t, fwd_ret))

        offset += n_bars

    if not sample_rows:
        raise ValueError("No valid training samples built from universe panel.")

    meta_df = pd.DataFrame(sample_rows, columns=["date", "code", "pos", "fwd_ret"])
    meta_df = meta_df.sort_values(["date", "code"]).reset_index(drop=True)

    # Cross-sectional excess return & z-score per trading day
    cs_mean = meta_df.groupby("date")["fwd_ret"].transform("mean")
    cs_std = meta_df.groupby("date")["fwd_ret"].transform("std").fillna(0.02).clip(lower=1e-4)
    meta_df["excess_raw"] = meta_df["fwd_ret"] - cs_mean
    meta_df["y_alpha"] = (meta_df["excess_raw"] / cs_std).clip(-3.0, 3.0)
    meta_df["y_dir"] = (meta_df["excess_raw"] > 0.0).astype(np.float32)

    all_features = torch.cat(feat_chunks, dim=0).contiguous()
    return UniverseSampleIndex(
        all_features=all_features,
        dates=meta_df["date"].to_numpy(),
        codes=meta_df["code"].to_numpy(),
        global_end_pos=torch.tensor(meta_df["pos"].to_numpy(), dtype=torch.long),
        y_alpha=torch.tensor(meta_df["y_alpha"].to_numpy(), dtype=torch.float32),
        y_excess_raw=torch.tensor(meta_df["excess_raw"].to_numpy(), dtype=torch.float32),
        y_dir=torch.tensor(meta_df["y_dir"].to_numpy(), dtype=torch.float32),
        seq_len=seq_len,
    )


def build_stock_inference_sequences(
    df: pd.DataFrame,
    seq_len: int = 30,
    z_norm_window: int = 60,
    clip_z: float = 5.0,
) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Build causal sequence tensor [M, seq_len, F] and aligned bar indices [M]
    for one stock (used in OOS watchlist inference & backtest).
    """
    feats, first_valid = compute_pure_ohlcv_features(df, z_norm_window=z_norm_window, clip_z=clip_z)
    n_bars = len(df)
    start_t = max(first_valid + seq_len - 1, seq_len - 1)
    if start_t >= n_bars:
        return torch.empty((0, seq_len, feats.shape[1]), dtype=torch.float32), np.array([], dtype=np.int64)

    seqs = []
    idxs = []
    for t in range(start_t, n_bars):
        seqs.append(feats[t - seq_len + 1 : t + 1])
        idxs.append(t)

    return torch.from_numpy(np.stack(seqs, axis=0)), np.array(idxs, dtype=np.int64)

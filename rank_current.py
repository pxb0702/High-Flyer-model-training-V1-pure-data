"""
Live / Latest-Close Cross-Sectional Ranking & Version Comparison Script (highflyer_v1).
Supports switching between:
  - `fold3`       (trained 2018-01 ~ 2024-06-30, val 2024-07 ~ 2024-12-20)
  - `prod_latest` (trained 2018-01 ~ 2026-06-30, val 2026-07 ~ 2026-12-01)
Or comparing both side-by-side (`--compare`).

Usage:
  python highflyer_v1/rank_current.py --ckpt prod_latest
  python highflyer_v1/rank_current.py --ckpt fold3
  python highflyer_v1/rank_current.py --compare
"""

import argparse
import os
import sys
from typing import Dict, Tuple

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import numpy as np
import pandas as pd
import torch
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from config import HighFlyerV1Config
from core.data_feed import (
    DATA_DIR,
    UNIVERSE_CACHE_DIR,
    WATCHLIST_CACHE_DIR,
    fetch_universe_constituents,
    load_stock_daily,
)
from core.features import NUM_FEATURES, compute_pure_ohlcv_features
from core.models import build_model
from core.watchlist import load_watchlist


def _resolve_ckpt_path(ckpt_name: str, model_type: str) -> str:
    ckpt_dir = os.path.join(DATA_DIR, "checkpoints")
    if ckpt_name == "fold3":
        return os.path.join(ckpt_dir, f"fold3_2025_2026_{model_type}.pt")
    if ckpt_name == "fold2":
        return os.path.join(ckpt_dir, f"fold2_2023_2024_{model_type}.pt")
    if ckpt_name == "fold1":
        return os.path.join(ckpt_dir, f"fold1_2021_2022_{model_type}.pt")
    if ckpt_name == "prod_latest":
        return os.path.join(ckpt_dir, f"prod_latest_{model_type}.pt")
    if ckpt_name == "auto":
        prod_p = os.path.join(ckpt_dir, f"prod_latest_{model_type}.pt")
        return prod_p if os.path.exists(prod_p) else os.path.join(ckpt_dir, f"fold3_2025_2026_{model_type}.pt")
    candidate = os.path.join(ckpt_dir, f"{ckpt_name}_{model_type}.pt")
    if os.path.exists(candidate):
        return candidate
    return ckpt_name


def _score_pool(ckpt_path: str, cfg: HighFlyerV1Config, x_tensor: torch.Tensor, df_meta: pd.DataFrame) -> pd.DataFrame:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(
        model_type=cfg.model_type,
        num_features=NUM_FEATURES,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        seq_len=cfg.seq_len,
        dropout=cfg.dropout,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    df_out = df_meta.copy().reset_index(drop=True)
    with torch.no_grad():
        pa, pl = model(x_tensor)
        df_out["pred_alpha"] = pa.numpy()
        df_out["pred_prob"] = torch.sigmoid(pl).numpy()

    df_out = df_out.sort_values("pred_alpha", ascending=False).reset_index(drop=True)
    n_total = len(df_out)
    df_out["rank"] = np.arange(1, n_total + 1)
    df_out["top_pct"] = (df_out["rank"] / n_total) * 100.0
    return df_out


def _load_latest_pool(cfg: HighFlyerV1Config, refresh: bool = False) -> Tuple[torch.Tensor, pd.DataFrame, str]:
    watchlist = load_watchlist()
    watch_map = {w["code"]: w["name"] for w in watchlist}

    constituents = fetch_universe_constituents(cfg.universe_index)
    stock_entries = {item["code"]: (item["name"], UNIVERSE_CACHE_DIR) for item in constituents}
    for w in watchlist:
        stock_entries[w["code"]] = (w["name"], WATCHLIST_CACHE_DIR)

    records = []
    seqs = []
    for code, (name, cache_dir) in sorted(stock_entries.items()):
        df = load_stock_daily(
            code=code,
            start_date="2025-01-01",
            cache_dir=cache_dir,
            force_refresh=refresh,
            min_bars=cfg.seq_len + 20,
        )
        if df is None or len(df) < cfg.seq_len + 20:
            continue
        feats, first_valid = compute_pure_ohlcv_features(df, z_norm_window=cfg.z_norm_window, clip_z=cfg.clip_z)
        if len(df) - 1 < first_valid + cfg.seq_len - 1:
            continue

        last_row = df.iloc[-1]
        seqs.append(feats[-cfg.seq_len:])
        records.append({
            "code": code,
            "name": name,
            "date": str(last_row["date"])[:10],
            "close": float(last_row["close"]),
            "pct_change": float(last_row.get("pct_change", 0.0)),
            "is_watchlist": code in watch_map,
        })

    if not seqs:
        raise RuntimeError("No valid stocks available for ranking.")

    df_meta = pd.DataFrame(records)
    target_date = df_meta["date"].value_counts().index[0]
    active_mask = (df_meta["date"] == target_date).to_numpy()
    x_tensor = torch.from_numpy(np.stack([s for s, keep in zip(seqs, active_mask) if keep], axis=0))
    df_active = df_meta[active_mask].copy().reset_index(drop=True)
    return x_tensor, df_active, target_date


def main():
    parser = argparse.ArgumentParser(description="Rank A-share pool with highflyer_v1 checkpoints")
    parser.add_argument("--model", type=str, default="gru_attn", choices=["gru_attn", "tcn", "transformer"])
    parser.add_argument("--universe", type=str, default="000300")
    parser.add_argument("--ckpt", type=str, default="auto", help="auto | fold3 | prod_latest | path/to/ckpt.pt")
    parser.add_argument("--compare", action="store_true", help="Compare fold3 (to 2024-06) vs prod_latest (to 2026-06)")
    parser.add_argument("--refresh", action="store_true", help="Force refresh market data")
    parser.add_argument("--top_k", type=int, default=20)
    args = parser.parse_args()

    console = Console()
    cfg = HighFlyerV1Config(model_type=args.model, universe_index=args.universe)
    x_tensor, df_active, target_date = _load_latest_pool(cfg, refresh=args.refresh)
    n_total = len(df_active)

    if args.compare:
        p_fold3 = _resolve_ckpt_path("fold3", cfg.model_type)
        p_prod = _resolve_ckpt_path("prod_latest", cfg.model_type)
        if not os.path.exists(p_fold3) or not os.path.exists(p_prod):
            raise FileNotFoundError(f"Both checkpoints required for --compare: {p_fold3} and {p_prod}")

        df_f3 = _score_pool(p_fold3, cfg, x_tensor, df_active)
        df_pr = _score_pool(p_prod, cfg, x_tensor, df_active)

        df_pr.to_csv(os.path.join(DATA_DIR, f"latest_ranking_{target_date}_prod_latest.csv"), index=False, encoding="utf-8-sig")
        df_f3.to_csv(os.path.join(DATA_DIR, f"latest_ranking_{target_date}_fold3.csv"), index=False, encoding="utf-8-sig")

        merged = df_pr.merge(
            df_f3[["code", "pred_alpha", "pred_prob", "rank", "top_pct"]],
            on="code",
            suffixes=("_prod", "_fold3"),
        )
        merged["rank_diff"] = merged["rank_fold3"] - merged["rank_prod"]  # positive = improved in prod_latest
        rank_corr = float(merged["rank_prod"].corr(merged["rank_fold3"]))
        alpha_corr = float(merged["pred_alpha_prod"].corr(merged["pred_alpha_fold3"]))

        out_cmp = os.path.join(DATA_DIR, f"ranking_comparison_{target_date}_fold3_vs_prod.csv")
        merged.to_csv(out_cmp, index=False, encoding="utf-8-sig")

        console.print(Panel(
            f"[bold cyan]版本对比: fold3 (截至2024-06) vs prod_latest (截至2026-06)[/bold cyan]\n"
            f"交易日期: [green]{target_date}[/green] | 参与股票: [yellow]{n_total}[/yellow] | 张量: {tuple(x_tensor.shape)}\n"
            f"全池排名相关性 (Rank Corr): [cyan]{rank_corr:.4f}[/cyan] | Alpha 分数相关性: [cyan]{alpha_corr:.4f}[/cyan]",
            border_style="cyan",
        ))

        top_tbl = Table(title=f"prod_latest (截至2026-06) Top {args.top_k} 对比 fold3", header_style="bold green")
        for col in ("ProdRank", "Fold3Rank", "ΔRank", "Code", "Name", "Chg%", "Prod_α", "Prod_P", "Fold3_α", "Watchlist"):
            top_tbl.add_column(col)
        for _, r in merged.sort_values("rank_prod").head(args.top_k).iterrows():
            mark = "★ 自选" if r["is_watchlist"] else ""
            diff_str = f"{int(r['rank_diff']):+d}"
            top_tbl.add_row(
                str(int(r["rank_prod"])), str(int(r["rank_fold3"])), diff_str,
                r["code"], r["name"], f"{r['pct_change']:+.2f}%",
                f"{r['pred_alpha_prod']:+.4f}", f"{r['pred_prob_prod']:.4f}", f"{r['pred_alpha_fold3']:+.4f}", mark,
            )
        console.print(top_tbl)

        wl_tbl = Table(title=f"9 只自选股双版本排名对比（共 {n_total} 只）", header_style="bold yellow")
        for col in ("Code", "Name", "Chg%", "Fold3(2024-06)", "Prod(2026-06)", "ΔRank", "Fold3_α / P", "Prod_α / P"):
            wl_tbl.add_column(col)
        for _, r in merged[merged["is_watchlist"]].sort_values("rank_prod").iterrows():
            wl_tbl.add_row(
                r["code"], r["name"], f"{r['pct_change']:+.2f}%",
                f"#{int(r['rank_fold3'])} ({r['top_pct_fold3']:.1f}%)",
                f"#{int(r['rank_prod'])} ({r['top_pct_prod']:.1f}%)",
                f"{int(r['rank_diff']):+d}",
                f"{r['pred_alpha_fold3']:+.4f} / {r['pred_prob_fold3']:.4f}",
                f"{r['pred_alpha_prod']:+.4f} / {r['pred_prob_prod']:.4f}",
            )
        console.print(wl_tbl)
        console.print(f"[green]对比结果已保存 -> {out_cmp}[/green]")
        return

    ckpt_path = _resolve_ckpt_path(args.ckpt, cfg.model_type)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    df_active = _score_pool(ckpt_path, cfg, x_tensor, df_active)
    ckpt_tag = os.path.basename(ckpt_path).replace(f"_{cfg.model_type}.pt", "")
    out_csv = os.path.join(DATA_DIR, f"latest_ranking_{target_date}_{ckpt_tag}.csv")
    df_active.to_csv(out_csv, index=False, encoding="utf-8-sig")

    console.print(Panel(
        f"[bold cyan]highflyer_v1 ({cfg.model_type.upper()}) 最新收盘截面推理排名[/bold cyan]\n"
        f"交易日期: [green]{target_date}[/green] | 有效股票数: [yellow]{n_total}[/yellow] | "
        f"权重: [white]{os.path.basename(ckpt_path)}[/white]",
        border_style="cyan",
    ))

    top_tbl = Table(title=f"全池预测 Top {args.top_k}（{ckpt_tag}）", header_style="bold green")
    for col in ("Rank", "Top%", "Code", "Name", "Close", "Chg%", "pred_alpha", "pred_prob", "Watchlist"):
        top_tbl.add_column(col)
    for _, r in df_active.head(args.top_k).iterrows():
        top_tbl.add_row(
            str(r["rank"]), f"{r['top_pct']:.1f}%", r["code"], r["name"],
            f"{r['close']:.2f}", f"{r['pct_change']:+.2f}%",
            f"{r['pred_alpha']:+.4f}", f"{r['pred_prob']:.4f}", "★ 自选" if r["is_watchlist"] else "",
        )
    console.print(top_tbl)

    wl_tbl = Table(title=f"9 只自选股在 {n_total} 只中的最新排名（{ckpt_tag}）", header_style="bold yellow")
    for col in ("Rank", "Top%", "Code", "Name", "Close", "Chg%", "pred_alpha", "pred_prob"):
        wl_tbl.add_column(col)
    for _, r in df_active[df_active["is_watchlist"]].sort_values("rank").iterrows():
        wl_tbl.add_row(
            f"{r['rank']} / {n_total}", f"前 {r['top_pct']:.1f}%", r["code"], r["name"],
            f"{r['close']:.2f}", f"{r['pct_change']:+.2f}%",
            f"{r['pred_alpha']:+.4f}", f"{r['pred_prob']:.4f}",
        )
    console.print(wl_tbl)
    console.print(f"[green]已保存排名 -> {out_csv}[/green]")


if __name__ == "__main__":
    main()

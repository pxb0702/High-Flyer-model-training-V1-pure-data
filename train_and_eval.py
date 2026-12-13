"""
End-to-End Pipeline for High-Flyer Style Pure-Data Quantitative Model V1 (highflyer_v1).
Steps:
  1. Sync CSI 300 / CSI 500 pure daily OHLCV universe (excluding the 9 watchlist stocks).
  2. Build leak-free causal pure-data sequence dataset [TotalBars, F] + CS excess targets.
  3. Run Purged Walk-Forward PyTorch training (Fold 1: 2021-22, Fold 2: 2023-24, Fold 3: 2025-26).
  4. Generate 100% Double-OOS predictions on the 9 watchlist stocks (2021-01-01 ~ latest).
  5. Evaluate strict A-share portfolio backtest & save artifacts.

Usage:
  python highflyer_v1/train_and_eval.py --model gru_attn --universe 000300 --epochs 20
"""

import argparse
import json
import os
import sys
import time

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
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from config import HighFlyerV1Config
from core.data_feed import DATA_DIR, WATCHLIST_CACHE_DIR, load_stock_daily, load_universe_panel
from core.engine import BacktestEngineHF
from core.features import NUM_FEATURES, build_universe_dataset
from core.metrics import calculate_performance_metrics
from core.trainer import (
    DEFAULT_WALKFORWARD_FOLDS,
    build_dynamic_prod_fold,
    compute_cross_sectional_metrics,
    predict_watchlist_walkforward,
    train_single_fold,
)
from core.watchlist import load_watchlist


def main():
    parser = argparse.ArgumentParser(description="High-Flyer Pure-Data Model V1 Train & Eval")
    parser.add_argument("--model", type=str, default="gru_attn", choices=["gru_attn", "tcn", "transformer"])
    parser.add_argument("--universe", type=str, default="000300", help="000300 (CSI300), 000905 (CSI500), or csi800")
    parser.add_argument("--max_stocks", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--seq_len", type=int, default=30)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--entry_prob", type=float, default=0.54)
    parser.add_argument("--exit_prob", type=float, default=0.46)
    parser.add_argument("--prod", action="store_true", help="Train dynamic monthly production checkpoint (prod_YYYYMM + prod_latest) without overwriting walk-forward fold1-3")
    parser.add_argument("--as_of", type=str, default=None, help="Anchor date YYYY-MM-DD for dynamic --prod window (defaults to today)")
    args = parser.parse_args()

    console = Console()
    cfg = HighFlyerV1Config(
        universe_index=args.universe,
        max_universe_stocks=args.max_stocks,
        model_type=args.model,
        epochs=args.epochs,
        hidden_dim=args.hidden,
        seq_len=args.seq_len,
        horizon=args.horizon,
        entry_score_threshold=args.entry_prob,
        exit_score_threshold=args.exit_prob,
    )

    watchlist = load_watchlist()
    watch_codes = [w["code"] for w in watchlist]

    console.print(Panel(
        f"[bold cyan]幻方风格纯数据量化模型 V1 (highflyer_v1)[/bold cyan]\n"
        f"Architecture: [yellow]{cfg.model_type.upper()}[/yellow] (hidden={cfg.hidden_dim}, layers={cfg.num_layers}) | "
        f"Features: [green]{NUM_FEATURES} 纯量价通道 (零人工规则)[/green]\n"
        f"Universe: [white]{cfg.universe_index}[/white] (严格剔除 9 只自选股实现双重样本外 Double-OOS) | "
        f"Window: {cfg.train_start_date} ~ Latest",
        border_style="cyan",
    ))

    # 1. Load / sync universe panel
    t0 = time.time()
    console.print(f"[bold yellow]1/4 Syncing training universe ({cfg.universe_index}, max={cfg.max_universe_stocks})...[/bold yellow]")
    panel, _ = load_universe_panel(
        universe_index=cfg.universe_index,
        exclude_codes=watch_codes if cfg.exclude_watchlist_from_train else [],
        start_date=cfg.train_start_date,
        max_stocks=cfg.max_universe_stocks,
        min_bars=cfg.min_stock_bars,
    )
    console.print(f"Loaded [bold green]{len(panel)}[/bold green] training stocks in {time.time() - t0:.1f}s")

    # 2. Build pure-data tensor dataset
    t1 = time.time()
    console.print("[bold yellow]2/4 Building leak-free causal pure-data tensors & cross-sectional targets...[/bold yellow]")
    dataset = build_universe_dataset(
        panel=panel,
        seq_len=cfg.seq_len,
        horizon=cfg.horizon,
        z_norm_window=cfg.z_norm_window,
        clip_z=cfg.clip_z,
    )
    console.print(
        f"Built [bold green]{len(dataset.y_alpha):,}[/bold green] samples across "
        f"[cyan]{len(np.unique(dataset.dates))}[/cyan] trading days "
        f"(shape={tuple(dataset.all_features.shape)}, seq_len={cfg.seq_len}) in {time.time() - t1:.1f}s"
    )

    # 3. Training (Walk-Forward or Production Latest)
    ckpt_dir = os.path.join(DATA_DIR, "checkpoints")
    if args.prod:
        prod_fold = build_dynamic_prod_fold(args.as_of)
        console.print(
            f"[bold yellow]3/4 Training {prod_fold.name} (Train {prod_fold.train_start}~{prod_fold.train_end} "
            f"| Val {prod_fold.val_start}~{prod_fold.val_end})...[/bold yellow]"
        )
        t_fold = time.time()
        prod_res = train_single_fold(dataset, prod_fold, cfg, checkpoint_dir=ckpt_dir, verbose=True)
        prod_res["elapsed_sec"] = round(time.time() - t_fold, 1)
        prod_summary = {
            "model_type": cfg.model_type,
            "universe_index": cfg.universe_index,
            "universe_stocks_loaded": len(panel),
            "total_samples": int(len(dataset.y_alpha)),
            "prod_fold": prod_res,
        }
        prod_summary_path = os.path.join(DATA_DIR, "prod_training_summary.json")
        with open(prod_summary_path, "w", encoding="utf-8") as f:
            json.dump(prod_summary, f, ensure_ascii=False, indent=2)
        console.print(f"\n[bold green]Saved archive checkpoint -> {prod_res['checkpoint']}[/bold green]")
        console.print(f"[bold green]Updated live alias -> {os.path.join(ckpt_dir, f'prod_latest_{cfg.model_type}.pt')}[/bold green]")
        console.print(f"[bold green]Saved production summary -> {prod_summary_path}[/bold green]")
        return

    console.print("[bold yellow]3/4 Training Purged Walk-Forward PyTorch models (IC-Aware Loss)...[/bold yellow]")
    fold_results = []
    for fold in DEFAULT_WALKFORWARD_FOLDS:
        t_fold = time.time()
        res = train_single_fold(dataset, fold, cfg, checkpoint_dir=ckpt_dir, verbose=True)
        res["elapsed_sec"] = round(time.time() - t_fold, 1)
        fold_results.append(res)

    # Evaluate universe OOS across the 3 walk-forward folds too (as a sanity check on CSI 300 OOS IC)
    from core.trainer import _predict_dataset_indices
    from core.models import build_model
    import torch

    oos_dates, oos_pred_a, oos_y_a, oos_y_raw = [], [], [], []
    for fold, res in zip(DEFAULT_WALKFORWARD_FOLDS, fold_results):
        mask = (dataset.dates >= fold.oos_start) & (dataset.dates <= fold.oos_end)
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        ckpt = torch.load(res["checkpoint"], map_location="cpu", weights_only=False)
        m = build_model(cfg.model_type, NUM_FEATURES, cfg.hidden_dim, cfg.num_layers, cfg.seq_len, cfg.dropout)
        m.load_state_dict(ckpt["model_state"])
        pa, _ = _predict_dataset_indices(m, dataset, idx, torch.device("cpu"))
        oos_dates.append(dataset.dates[idx])
        oos_pred_a.append(pa)
        oos_y_a.append(dataset.y_alpha[idx].numpy())
        oos_y_raw.append(dataset.y_excess_raw[idx].numpy())

    univ_oos_metrics = {}
    if oos_dates:
        univ_oos_metrics = compute_cross_sectional_metrics(
            np.concatenate(oos_dates),
            np.concatenate(oos_pred_a),
            np.concatenate(oos_y_a),
            np.concatenate(oos_y_raw),
        )
        console.print(Panel(
            f"[bold green]Universe Time-OOS (2021~2026) Cross-Sectional Alpha Quality:[/bold green] "
            f"IC = [cyan]{univ_oos_metrics['ic']:+.4f}[/cyan] (ICIR {univ_oos_metrics['icir']:+.2f}) | "
            f"RankIC = [cyan]{univ_oos_metrics['rank_ic']:+.4f}[/cyan] (RankICIR {univ_oos_metrics['rank_icir']:+.2f}) | "
            f"5D Top-Bottom Quintile Spread = [yellow]{univ_oos_metrics['q5_q1_spread_pct']:+.3f}%[/yellow]",
            border_style="green",
        ))

    # 4. Double-OOS Watchlist Prediction & Strict A-Share Backtest
    console.print("[bold yellow]4/4 Generating Double-OOS predictions & running strict A-share backtest on 9 watchlist stocks...[/bold yellow]")
    watch_dfs = {}
    for item in watchlist:
        df_w = load_stock_daily(
            code=item["code"],
            start_date=cfg.train_start_date,
            cache_dir=WATCHLIST_CACHE_DIR,
            min_bars=40,
        )
        if df_w is not None:
            watch_dfs[item["code"]] = df_w

    pred_dfs = predict_watchlist_walkforward(watch_dfs, fold_results, cfg)

    oos_dir = os.path.join(DATA_DIR, "oos_predictions")
    os.makedirs(oos_dir, exist_ok=True)

    tbl = Table(title="highflyer_v1 (Double-OOS 2021~2026) — 9-Stock Watchlist Backtest", header_style="bold cyan")
    for col in ("Code", "Name", "EvalDays", "HF_V1 Ret%", "Bench%", "Alpha%", "Sharpe", "MaxDD%", "Trades", "WinRate%", "PF", "Final(¥)"):
        tbl.add_column(col)

    portfolio_rows = []
    tot_init = 0.0
    tot_final = 0.0
    tot_bench = 0.0

    for item in watchlist:
        code = item["code"]
        name = item["name"]
        df_full = pred_dfs.get(code)
        if df_full is None or df_full.empty:
            continue

        # Save full OOS predictions CSV for standalone run_backtest.py & inspection
        df_full.to_csv(os.path.join(oos_dir, f"{code}_oos.csv"), index=False)

        # Slice strictly to evaluation window (>= 2021-01-01)
        df_eval = df_full[df_full["date"] >= pd.to_datetime(cfg.eval_start_date)].reset_index(drop=True)
        if len(df_eval) < 15:
            continue

        res = BacktestEngineHF(cfg).run(df_eval, stock_code=code)
        m = calculate_performance_metrics(res["equity_curve"], res["trades"], cfg.initial_cash)
        if not m:
            continue

        tot_init += cfg.initial_cash
        tot_final += m["final_equity"]
        tot_bench += cfg.initial_cash * (1.0 + m["benchmark_return_pct"] / 100.0)

        portfolio_rows.append({"code": code, "name": name, **m})
        tbl.add_row(
            code,
            name,
            str(m["trading_days"]),
            f"{m['total_return_pct']:+.2f}%",
            f"{m['benchmark_return_pct']:+.2f}%",
            f"{m['excess_return_pct']:+.2f}%",
            f"{m['sharpe_ratio']:.2f}",
            f"-{m['max_drawdown_pct']:.2f}%",
            str(m["total_trades"]),
            f"{m['win_rate_pct']:.1f}%",
            f"{m['profit_factor']:.2f}",
            f"¥{m['final_equity']:,.0f}",
        )

    tot_ret = (tot_final - tot_init) / tot_init * 100.0 if tot_init > 0 else 0.0
    tot_bench_ret = (tot_bench - tot_init) / tot_init * 100.0 if tot_init > 0 else 0.0
    tbl.add_row(
        "TOTAL", "9-Stock Equal", "-",
        f"{tot_ret:+.2f}%", f"{tot_bench_ret:+.2f}%", f"{tot_ret - tot_bench_ret:+.2f}%",
        "-", "-", str(sum(r["total_trades"] for r in portfolio_rows)), "-", "-", f"¥{tot_final:,.0f}",
    )
    console.print(tbl)

    summary_payload = {
        "model_type": cfg.model_type,
        "universe_index": cfg.universe_index,
        "universe_stocks_loaded": len(panel),
        "total_samples": int(len(dataset.y_alpha)),
        "folds": fold_results,
        "universe_oos_metrics": univ_oos_metrics,
        "portfolio_summary": {
            "initial_capital": round(tot_init, 2),
            "final_equity": round(tot_final, 2),
            "total_return_pct": round(tot_ret, 2),
            "benchmark_return_pct": round(tot_bench_ret, 2),
            "excess_return_pct": round(tot_ret - tot_bench_ret, 2),
        },
        "per_stock": portfolio_rows,
    }
    summary_path = os.path.join(DATA_DIR, "training_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)
    console.print(f"\n[bold green]Saved training summary -> {summary_path}[/bold green]")


if __name__ == "__main__":
    main()

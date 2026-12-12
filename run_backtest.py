"""
CLI Backtest Runner for High-Flyer Pure-Data V1 (highflyer_v1).
Usage:
  python highflyer_v1/run_backtest.py --code 002463
  python highflyer_v1/run_backtest.py --portfolio
"""

import argparse
import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from config import HighFlyerV1Config
from core.data_feed import DATA_DIR, WATCHLIST_CACHE_DIR, load_stock_daily
from core.engine import BacktestEngineHF
from core.metrics import calculate_performance_metrics
from core.trainer import FoldSpec, predict_watchlist_walkforward
from core.watchlist import load_watchlist


def _load_or_predict(code: str, cfg: HighFlyerV1Config) -> pd.DataFrame:
    oos_csv = os.path.join(DATA_DIR, "oos_predictions", f"{code}_oos.csv")
    if os.path.exists(oos_csv):
        df = pd.read_csv(oos_csv)
        df["date"] = pd.to_datetime(df["date"])
        return df

    ckpt_dir = os.path.join(DATA_DIR, "checkpoints")
    if not os.path.exists(ckpt_dir):
        raise FileNotFoundError("No trained checkpoints found. Run `python highflyer_v1/train_and_eval.py` first.")

    ckpts = sorted(
        os.path.join(ckpt_dir, f) for f in os.listdir(ckpt_dir) if f.endswith(f"_{cfg.model_type}.pt")
    )
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints for model={cfg.model_type} in {ckpt_dir}")

    df_raw = load_stock_daily(code=code, start_date=cfg.train_start_date, cache_dir=WATCHLIST_CACHE_DIR, min_bars=40)
    if df_raw is None:
        raise ValueError(f"Unable to load daily data for {code}")

    fold_results = [{"checkpoint": p} for p in ckpts]
    preds = predict_watchlist_walkforward({code: df_raw}, fold_results, cfg)
    return preds[code]


def run_single(code: str, cfg: HighFlyerV1Config, start_date: str = "2021-01-01"):
    console = Console()
    df_full = _load_or_predict(code, cfg)
    df_eval = df_full[df_full["date"] >= pd.to_datetime(start_date)].reset_index(drop=True)
    res = BacktestEngineHF(cfg).run(df_eval, stock_code=code)
    m = calculate_performance_metrics(res["equity_curve"], res["trades"], cfg.initial_cash)

    console.print(Panel(
        f"[bold cyan]幻方纯数据 V1 (highflyer_v1 — {cfg.model_type})[/bold cyan]\n"
        f"Code: [yellow]{code}[/yellow] | Eval Bars: {len(df_eval)} | "
        f"Entry P>={cfg.entry_score_threshold:.2f}, Exit P<={cfg.exit_score_threshold:.2f}",
        border_style="cyan",
    ))
    tbl = Table(title="OOS Performance Summary", header_style="bold magenta")
    tbl.add_column("Metric", style="cyan", width=26)
    tbl.add_column("HF_V1 Strategy", style="bold white", width=20)
    tbl.add_column("Buy & Hold", style="dim white", width=20)
    tbl.add_row("Total Return", f"{m['total_return_pct']:+.2f}%", f"{m['benchmark_return_pct']:+.2f}%")
    tbl.add_row("Excess Alpha", f"{m['excess_return_pct']:+.2f}%", "-")
    tbl.add_row("CAGR", f"{m['cagr_pct']:+.2f}%", f"{m['benchmark_cagr_pct']:+.2f}%")
    tbl.add_row("Sharpe / Sortino", f"{m['sharpe_ratio']:.2f} / {m['sortino_ratio']:.2f}", "-")
    tbl.add_row("Max Drawdown", f"-{m['max_drawdown_pct']:.2f}%", "-")
    tbl.add_row("Trades / WinRate / PF", f"{m['total_trades']} / {m['win_rate_pct']:.1f}% / {m['profit_factor']:.2f}", "-")
    tbl.add_row("Final Equity", f"¥{m['final_equity']:,.2f}", "-")
    console.print(tbl)


def run_portfolio(cfg: HighFlyerV1Config, start_date: str = "2021-01-01"):
    console = Console()
    watchlist = load_watchlist()
    tbl = Table(title=f"highflyer_v1 ({cfg.model_type}) — 9-Stock OOS Portfolio ({start_date}~)", header_style="bold cyan")
    for col in ("Code", "Name", "Days", "HF_V1 Ret%", "Bench%", "Alpha%", "Sharpe", "MaxDD%", "Trades", "WinRate%", "PF", "Final(¥)"):
        tbl.add_column(col)

    tot_init = tot_final = tot_bench = 0.0
    for item in watchlist:
        code = item["code"]
        df_full = _load_or_predict(code, cfg)
        df_eval = df_full[df_full["date"] >= pd.to_datetime(start_date)].reset_index(drop=True)
        res = BacktestEngineHF(cfg).run(df_eval, stock_code=code)
        m = calculate_performance_metrics(res["equity_curve"], res["trades"], cfg.initial_cash)
        tot_init += cfg.initial_cash
        tot_final += m["final_equity"]
        tot_bench += cfg.initial_cash * (1.0 + m["benchmark_return_pct"] / 100.0)
        tbl.add_row(
            code, item["name"], str(m["trading_days"]),
            f"{m['total_return_pct']:+.2f}%", f"{m['benchmark_return_pct']:+.2f}%", f"{m['excess_return_pct']:+.2f}%",
            f"{m['sharpe_ratio']:.2f}", f"-{m['max_drawdown_pct']:.2f}%",
            str(m["total_trades"]), f"{m['win_rate_pct']:.1f}%", f"{m['profit_factor']:.2f}", f"¥{m['final_equity']:,.0f}",
        )
    tot_ret = (tot_final - tot_init) / tot_init * 100.0
    tot_bench_ret = (tot_bench - tot_init) / tot_init * 100.0
    tbl.add_row(
        "TOTAL", "9-Stock Equal", "-",
        f"{tot_ret:+.2f}%", f"{tot_bench_ret:+.2f}%", f"{tot_ret - tot_bench_ret:+.2f}%",
        "-", "-", "-", "-", "-", f"¥{tot_final:,.0f}",
    )
    console.print(tbl)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--code", type=str, default="002463")
    p.add_argument("--portfolio", action="store_true")
    p.add_argument("--model", type=str, default="gru_attn")
    p.add_argument("--start", type=str, default="2021-01-01")
    p.add_argument("--entry_prob", type=float, default=0.54)
    p.add_argument("--exit_prob", type=float, default=0.46)
    a = p.parse_args()
    config = HighFlyerV1Config(
        model_type=a.model,
        entry_score_threshold=a.entry_prob,
        exit_score_threshold=a.exit_prob,
    )
    if a.portfolio:
        run_portfolio(config, start_date=a.start)
    else:
        run_single(a.code, config, start_date=a.start)

"""
Head-to-Head Comparison Across All 4 Agents on the 9-Stock Watchlist:
1. highflyer_v1 (Pure-Data Deep Learning, Double-OOS, 2021-01-01 ~ latest)
2. swing_daily  (Dual-Regime Daily Swing, 2021-01-01 ~ latest)
3. mean_revert  (Adaptive Statistical Mean Reversion, 2021-01-01 ~ latest)
4. midfreq_t0   (60m Intraday Multi-Factor + T+0, available ~1.5-2y intraday window)
"""

import json
import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF_DIR = os.path.dirname(os.path.abspath(__file__))

import pandas as pd
from rich.console import Console
from rich.table import Table


def _run_in_isolated_agent(agent_dir: str, fn):
    """Temporarily prepend agent_dir and clear conflicting 'config'/'core' imports."""
    saved_path = list(sys.path)
    saved_modules = {k: sys.modules.pop(k) for k in list(sys.modules.keys()) if k == "config" or k == "core" or k.startswith("core.")}
    try:
        sys.path.insert(0, agent_dir)
        return fn()
    finally:
        for k in list(sys.modules.keys()):
            if k == "config" or k == "core" or k.startswith("core."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path


def run_swing_daily(watchlist):
    def _exec():
        from config import TradingConfig
        from core.data_feed import load_stock_data
        from core.indicators import add_all_indicators
        from core.strategy import DualRegimeAdaptiveStrategy
        from core.engine import BacktestEngine
        from core.metrics import calculate_performance_metrics

        out = {}
        for item in watchlist:
            code = item["code"]
            cfg = TradingConfig()
            df = load_stock_data(code=code, start_date="2021-01-01")
            if df is None or len(df) < 30:
                continue
            df_ind = add_all_indicators(
                df, fast_ema=cfg.fast_ema, slow_ema=cfg.slow_ema, macd_signal=cfg.macd_signal,
                atr_period=cfg.atr_period, rsi_period=cfg.rsi_period, sma_fast=cfg.sma_fast, sma_trend=cfg.sma_trend,
            )
            strat = DualRegimeAdaptiveStrategy(
                fast_ema=cfg.fast_ema, slow_ema=cfg.slow_ema, macd_signal=cfg.macd_signal,
                sma_trend=cfg.sma_trend, sma_fast=cfg.sma_fast, slope_lookback=cfg.slope_lookback,
                enable_regime_filter=cfg.enable_regime_filter, enable_oversold_swing=cfg.enable_oversold_swing,
                lot_size=cfg.lot_size,
            )
            res = BacktestEngine(cfg).run(strat.generate_signals(df_ind), stock_code=code)
            out[code] = calculate_performance_metrics(res["equity_curve"], res["trades"], cfg.initial_cash)
        return out
    return _run_in_isolated_agent(os.path.join(ROOT_DIR, "swing_daily"), _exec)


def run_mean_revert(watchlist):
    def _exec():
        from config import MeanReversionConfig
        from core.data_feed import load_stock_data
        from core.indicators import add_all_indicators
        from core.strategy import AdaptiveMeanReversionStrategy
        from core.engine import BacktestEngineMR
        from core.metrics import calculate_performance_metrics

        out = {}
        for item in watchlist:
            code = item["code"]
            cfg = MeanReversionConfig()
            df = load_stock_data(code=code, start_date="2021-01-01")
            if df is None or len(df) < 20:
                continue
            df_ind = add_all_indicators(
                df, z_period=cfg.z_period, bb_std=cfg.bb_std, rsi_period=cfg.rsi_period,
                rsi_fast_period=cfg.rsi_fast_period, rsi_short_period=cfg.rsi_short_period,
                mean_exit_sma=cfg.mean_exit_sma, ker_period=cfg.ker_period, atr_period=cfg.atr_period,
                cmf_period=cfg.cmf_period, sma_fast=cfg.sma_fast, sma_trend=cfg.sma_trend,
            )
            strat = AdaptiveMeanReversionStrategy(
                stock_code=code, z_entry=cfg.z_entry, z_exit=cfg.z_exit, z_overbought=cfg.z_overbought,
                rsi_oversold=cfg.rsi_oversold, ker_max_trend=cfg.ker_max_trend, min_mr_score=cfg.min_mr_score,
                enable_regime_filter=cfg.enable_regime_filter, enable_extreme_snapback=cfg.enable_extreme_snapback,
                enable_sma5_mean_exit=cfg.enable_sma5_mean_exit,
            )
            res = BacktestEngineMR(cfg).run(strat.generate_signals(df_ind), stock_code=code)
            out[code] = calculate_performance_metrics(res["equity_curve"], res["trades"], cfg.initial_cash)
        return out
    return _run_in_isolated_agent(os.path.join(ROOT_DIR, "mean_revert"), _exec)


def run_highflyer_v1(watchlist):
    def _exec():
        from config import HighFlyerV1Config
        from core.data_feed import DATA_DIR
        from core.engine import BacktestEngineHF
        from core.metrics import calculate_performance_metrics

        cfg = HighFlyerV1Config()
        out = {}
        for item in watchlist:
            code = item["code"]
            oos_csv = os.path.join(DATA_DIR, "oos_predictions", f"{code}_oos.csv")
            if not os.path.exists(oos_csv):
                continue
            df = pd.read_csv(oos_csv)
            df["date"] = pd.to_datetime(df["date"])
            df = df[df["date"] >= pd.to_datetime("2021-01-01")].reset_index(drop=True)
            if len(df) < 15:
                continue
            res = BacktestEngineHF(cfg).run(df, stock_code=code)
            out[code] = calculate_performance_metrics(res["equity_curve"], res["trades"], cfg.initial_cash)
        return out
    return _run_in_isolated_agent(HF_DIR, _exec)


def main():
    console = Console()
    with open(os.path.join(HF_DIR, "data", "watchlist.json"), "r", encoding="utf-8") as f:
        watchlist = json.load(f)

    hf = run_highflyer_v1(watchlist)
    sw = run_swing_daily(watchlist)
    mr = run_mean_revert(watchlist)

    tbl = Table(title="9-Stock Daily Strategy Comparison (2021-01-01 ~ Latest, Equal ¥100k/Stock)", header_style="bold cyan")
    for col in (
        "Code", "Name", "Bench%",
        "HF_V1 Ret%", "HF_V1 Sharpe", "HF_V1 DD%",
        "Swing Ret%", "Swing Sharpe", "Swing DD%",
        "MR Ret%", "MR Sharpe", "MR DD%",
    ):
        tbl.add_column(col)

    totals = {"hf": 0.0, "sw": 0.0, "mr": 0.0, "bench": 0.0, "n": 0}
    rows_export = []
    for item in watchlist:
        code = item["code"]
        name = item["name"]
        m_hf = hf.get(code, {})
        m_sw = sw.get(code, {})
        m_mr = mr.get(code, {})
        bench = m_hf.get("benchmark_return_pct", m_sw.get("benchmark_return_pct", 0.0))

        totals["n"] += 1
        totals["bench"] += 100_000.0 * (1.0 + bench / 100.0)
        totals["hf"] += m_hf.get("final_equity", 100_000.0)
        totals["sw"] += m_sw.get("final_equity", 100_000.0)
        totals["mr"] += m_mr.get("final_equity", 100_000.0)

        tbl.add_row(
            code, name, f"{bench:+.1f}%",
            f"{m_hf.get('total_return_pct', 0):+.1f}%", f"{m_hf.get('sharpe_ratio', 0):.2f}", f"-{m_hf.get('max_drawdown_pct', 0):.1f}%",
            f"{m_sw.get('total_return_pct', 0):+.1f}%", f"{m_sw.get('sharpe_ratio', 0):.2f}", f"-{m_sw.get('max_drawdown_pct', 0):.1f}%",
            f"{m_mr.get('total_return_pct', 0):+.1f}%", f"{m_mr.get('sharpe_ratio', 0):.2f}", f"-{m_mr.get('max_drawdown_pct', 0):.1f}%",
        )
        rows_export.append({
            "code": code,
            "name": name,
            "bench_ret_pct": bench,
            "hf_v1_ret_pct": m_hf.get("total_return_pct"),
            "hf_v1_sharpe": m_hf.get("sharpe_ratio"),
            "hf_v1_maxdd_pct": m_hf.get("max_drawdown_pct"),
            "hf_v1_trades": m_hf.get("total_trades"),
            "swing_ret_pct": m_sw.get("total_return_pct"),
            "swing_sharpe": m_sw.get("sharpe_ratio"),
            "swing_maxdd_pct": m_sw.get("max_drawdown_pct"),
            "swing_trades": m_sw.get("total_trades"),
            "mr_ret_pct": m_mr.get("total_return_pct"),
            "mr_sharpe": m_mr.get("sharpe_ratio"),
            "mr_maxdd_pct": m_mr.get("max_drawdown_pct"),
            "mr_trades": m_mr.get("total_trades"),
        })

    init_tot = totals["n"] * 100_000.0
    tbl.add_row(
        "TOTAL", f"¥{init_tot:,.0f}", f"{(totals['bench']/init_tot - 1)*100:+.2f}%",
        f"{(totals['hf']/init_tot - 1)*100:+.2f}%", "-", f"¥{totals['hf']:,.0f}",
        f"{(totals['sw']/init_tot - 1)*100:+.2f}%", "-", f"¥{totals['sw']:,.0f}",
        f"{(totals['mr']/init_tot - 1)*100:+.2f}%", "-", f"¥{totals['mr']:,.0f}",
    )
    console.print(tbl)

    out_csv = os.path.join(HF_DIR, "data", "agent_comparison_daily.csv")
    pd.DataFrame(rows_export).to_csv(out_csv, index=False, encoding="utf-8-sig")
    console.print(f"[green]Saved comparison table -> {out_csv}[/green]")


if __name__ == "__main__":
    main()

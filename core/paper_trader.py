"""
Live Shared-Capital Portfolio Paper Trading Engine for High-Flyer Pure-Data V1 (highflyer_v1).
Requirements honored:
  1. Full A-share pool (CSI 300 + 9 watchlist stocks = ~302 stocks), NOT restricted to 9 stocks.
  2. Shared initial capital: RMB 1,000,000 (100万), NO fixed per-stock allocation.
  3. Strict single-stock diversification cap: <= RMB 400,000 (40万) per stock.
  4. Autonomous model-driven Buy/Sell rotation maximizing expected alpha under strict risk controls:
     - Daily T+1 settlement & 100-share lot size & limit-up / limit-down locks
     - Realistic A-share fees (万三 min ¥5, 0.05% sell stamp duty, 0.001% transfer fee, 0.08% slippage)
     - Hourly intraday risk guard (Hard SL, Take-Profit, Trailing Profit Lock)
     - Tail-of-day (14:50+) full-pool cross-sectional inference & portfolio rotation
     - Immediate WeChat push on Buy/Sell & 15:05 daily closing report table
"""

import ctypes
from datetime import datetime, timedelta
import json
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from config import HighFlyerV1Config
from core.data_feed import DATA_DIR, get_daily_limit_pct, load_universe_panel
from core.features import NUM_FEATURES, build_universe_dataset, compute_pure_ohlcv_features
from core.live_feed import load_universe_with_live
from core.models import build_model
from core.notifier import send_wechat_message
from core.trainer import build_dynamic_prod_fold, sync_checkpoints_registry, train_single_fold
from core.watchlist import load_watchlist

PORTFOLIO_FILE = os.path.join(DATA_DIR, "paper_portfolio.json")
LATEST_REPORT_MD = os.path.join(DATA_DIR, "daily_closing_report_latest.md")
INITIAL_CAPITAL = 1_000_000.0
MAX_PER_STOCK_CASH = 400_000.0


def _is_a_share_trading_window(now: Optional[datetime] = None) -> bool:
    now = now or datetime.now()
    if now.weekday() >= 5:
        return False
    hm = now.hour * 60 + now.minute
    return (9 * 60 + 30 <= hm <= 11 * 60 + 32) or (13 * 60 <= hm <= 15 * 60 + 2)


def _is_rebalance_window(now: Optional[datetime] = None) -> bool:
    """Tail-of-day window (14:48 ~ 15:02) when daily volume aligns cleanly with training distribution."""
    now = now or datetime.now()
    if now.weekday() >= 5:
        return False
    hm = now.hour * 60 + now.minute
    return 14 * 60 + 48 <= hm <= 15 * 60 + 2


def _is_after_market_close(now: Optional[datetime] = None) -> bool:
    now = now or datetime.now()
    if now.weekday() >= 5:
        return False
    hm = now.hour * 60 + now.minute
    return hm >= 15 * 60 + 5


def _is_last_weekend_of_month(now: Optional[datetime] = None) -> bool:
    """True on the last Saturday or Sunday of the month after 09:00."""
    now = now or datetime.now()
    if now.hour < 9:
        return False
    if now.weekday() == 5:
        return (now + timedelta(days=7)).month != now.month
    if now.weekday() == 6:
        return (now + timedelta(days=6)).month != now.month
    return False


class PaperTradingManagerHF:
    def __init__(self):
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._scheduler_thread: Optional[threading.Thread] = None
        self._retrain_thread: Optional[threading.Thread] = None
        self._retrain_status: Dict[str, Any] = {"running": False, "last_message": ""}
        self._model_cache: Dict[str, Any] = {}

    def default_strategy_params(self) -> Dict[str, Any]:
        return {
            "ckpt_mode": "prod_latest",     # "prod_latest", "prod_YYYYMM", or "fold3"
            "auto_monthly_retrain": True,   # Automatically retrain & archive on last weekend of month
            "regime_ma20_enabled": True,    # MA20 market regime guard (reduce max positions when universe drops below MA20)
            "bear_max_positions": 2,        # Max holdings allowed when 302-stock equal-weight index < MA20 (half-position defense)
            "max_positions": 4,             # Target concurrent holdings in bull/normal regime
            "max_per_stock_cash": MAX_PER_STOCK_CASH,
            "entry_top_pct": 0.10,          # Must rank inside Top 10% of 302-stock pool
            "exit_rank_pct": 0.25,          # Exit if rank deteriorates outside Top 25% (after min_hold)
            "min_entry_alpha": 0.02,        # Minimum predicted standardized excess alpha
            "min_entry_prob": 0.48,         # Minimum predicted outperformance probability
            "min_holding_days": 3,          # Minimum hold days before rank-drop rotation (T+1 always honored)
            "max_holding_days": 12,         # Stagnant capital recycling limit
            "stop_loss_pct": 0.08,          # Hard stop-loss (auto-scaled 1.25x for 20% ChiNext/STAR)
            "take_profit_pct": 0.18,        # Target swing take-profit
            "trailing_activate_pct": 0.08,  # Activate trailing lock after +8%
            "trailing_drawdown_pct": 0.05,  # Pullback tolerance from peak
        }

    def create_initial_portfolio(self) -> Dict[str, Any]:
        now = datetime.now()
        now_str = now.strftime("%Y-%m-%d %H:%M:%S")
        return {
            "version": "hf_v1_pool",
            "created_at": now_str,
            "initial_capital": INITIAL_CAPITAL,
            "cash": INITIAL_CAPITAL,
            "realized_pnl": 0.0,
            "total_fees": 0.0,
            "positions": {},
            "latest_rankings": [],
            "latest_market_date": "",
            "latest_pool_size": 0,
            "latest_regime": {"above_ma20": True, "bias_pct": 0.0, "date": ""},
            "trades": [],
            "daily_reports": [],
            "strategy_params": self.default_strategy_params(),
            "last_hourly_check": "",
            "last_hourly_epoch": 0.0,
            "last_rebalance_date": "",
            "last_daily_report_date": "",
            "last_retrain_month": now.strftime("%Y-%m"),
        }

    def load_portfolio(self) -> Dict[str, Any]:
        os.makedirs(DATA_DIR, exist_ok=True)
        if os.path.exists(PORTFOLIO_FILE):
            try:
                with open(PORTFOLIO_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "initial_capital" in data:
                    defaults = self.default_strategy_params()
                    sp = dict(defaults)
                    sp.update(data.get("strategy_params", {}))
                    data["strategy_params"] = sp
                    return data
            except Exception as e:
                print(f"[PaperTraderHF] Error loading portfolio: {e}")
        p = self.create_initial_portfolio()
        self.save_portfolio(p)
        return p

    def save_portfolio(self, portfolio: Dict[str, Any]) -> None:
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(PORTFOLIO_FILE, "w", encoding="utf-8") as f:
            json.dump(portfolio, f, ensure_ascii=False, indent=2)

    def reset_portfolio(self) -> Dict[str, Any]:
        with self._lock:
            p = self.create_initial_portfolio()
            self.save_portfolio(p)
            return self._build_summary(p)

    def update_strategy_params(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            p = self.load_portfolio()
            sp = p["strategy_params"]
            for k in sp:
                if k in updates:
                    if k == "ckpt_mode":
                        sp[k] = str(updates[k])
                    elif k in ("auto_monthly_retrain", "regime_ma20_enabled"):
                        sp[k] = bool(updates[k])
                    elif k in ("max_positions", "bear_max_positions", "min_holding_days", "max_holding_days"):
                        sp[k] = max(1, int(updates[k]))
                    else:
                        sp[k] = float(updates[k])
            # Enforce user's strict hard cap <= 400,000 RMB per stock
            sp["max_per_stock_cash"] = min(MAX_PER_STOCK_CASH, max(50_000.0, float(sp["max_per_stock_cash"])))
            sp["max_positions"] = max(2, min(10, int(sp["max_positions"])))
            sp["bear_max_positions"] = max(1, min(sp["max_positions"], int(sp.get("bear_max_positions", 2))))
            p["strategy_params"] = sp
            self.save_portfolio(p)
            return self._build_summary(p)

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        return sync_checkpoints_registry(os.path.join(DATA_DIR, "checkpoints"))

    def _get_model(self, ckpt_mode: str, cfg: HighFlyerV1Config) -> Tuple[torch.nn.Module, str]:
        ckpt_dir = os.path.join(DATA_DIR, "checkpoints")
        if ckpt_mode == "fold3":
            path = os.path.join(ckpt_dir, f"fold3_2025_2026_{cfg.model_type}.pt")
        elif ckpt_mode == "fold2":
            path = os.path.join(ckpt_dir, f"fold2_2023_2024_{cfg.model_type}.pt")
        elif ckpt_mode == "fold1":
            path = os.path.join(ckpt_dir, f"fold1_2021_2022_{cfg.model_type}.pt")
        elif ckpt_mode and os.path.exists(os.path.join(ckpt_dir, f"{ckpt_mode}_{cfg.model_type}.pt")):
            path = os.path.join(ckpt_dir, f"{ckpt_mode}_{cfg.model_type}.pt")
        else:
            path = os.path.join(ckpt_dir, f"prod_latest_{cfg.model_type}.pt")
            if not os.path.exists(path):
                path = os.path.join(ckpt_dir, f"fold3_2025_2026_{cfg.model_type}.pt")

        if not os.path.exists(path):
            raise FileNotFoundError(f"Model checkpoint missing: {path}")

        mtime = os.path.getmtime(path)
        cached = self._model_cache.get(path)
        if cached and cached["mtime"] == mtime:
            return cached["model"], os.path.basename(path)

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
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
        self._model_cache[path] = {"mtime": mtime, "model": model}
        return model, os.path.basename(path)

    @staticmethod
    def _compute_universe_ma20_regime(panel: Dict[str, pd.DataFrame], active_date: str) -> Dict[str, Any]:
        """Compute 302-stock equal-weight index vs its 20-day MA as market regime guard."""
        daily_rets: Dict[str, List[float]] = {}
        for df in panel.values():
            sub = df.tail(45)
            dts = sub["date"].astype(str).str[:10].tolist()
            pcts = pd.to_numeric(sub["pct_change"], errors="coerce").fillna(0.0).tolist()
            for dt_s, p in zip(dts, pcts):
                if dt_s <= active_date:
                    daily_rets.setdefault(dt_s, []).append(float(p) / 100.0)
        sorted_dts = sorted(daily_rets.keys())[-35:]
        if len(sorted_dts) < 20:
            return {"above_ma20": True, "index_val": 1.0, "ma20_val": 1.0, "bias_pct": 0.0, "date": active_date}
        idx_series = []
        val = 1.0
        for d in sorted_dts:
            val *= (1.0 + float(np.mean(daily_rets[d])))
            idx_series.append(val)
        cur = idx_series[-1]
        ma20 = float(np.mean(idx_series[-20:]))
        bias = ((cur / ma20 - 1.0) * 100.0) if ma20 > 0 else 0.0
        return {
            "above_ma20": bool(cur >= ma20),
            "index_val": round(float(cur), 4),
            "ma20_val": round(float(ma20), 4),
            "bias_pct": round(float(bias), 2),
            "date": active_date,
        }

    def _score_universe(self, ckpt_mode: str) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], str, str, Dict[str, Any]]:
        cfg = HighFlyerV1Config()
        model, ckpt_name = self._get_model(ckpt_mode, cfg)
        panel, names, live_quotes, active_date = load_universe_with_live(
            universe_index=cfg.universe_index,
            min_bars=cfg.seq_len + 20,
            scale_intraday_volume=True,
        )
        regime_info = self._compute_universe_ma20_regime(panel, active_date)
        watchlist_codes = {w["code"] for w in load_watchlist()}

        seqs = []
        meta = []
        for code, df in sorted(panel.items()):
            last_dt = str(df["date"].iloc[-1])[:10]
            if last_dt != active_date:
                continue
            feats, first_valid = compute_pure_ohlcv_features(df, z_norm_window=cfg.z_norm_window, clip_z=cfg.clip_z)
            if len(df) - 1 < first_valid + cfg.seq_len - 1:
                continue

            row = df.iloc[-1]
            pct_chg = float(row.get("pct_change", 0.0))
            lim = get_daily_limit_pct(code)
            q = live_quotes.get(code, {})
            seqs.append(feats[-cfg.seq_len:])
            meta.append({
                "code": code,
                "name": names.get(code, code),
                "date": last_dt,
                "time": q.get("time", "15:00:00"),
                "close": round(float(row["close"]), 3),
                "high": round(float(row["high"]), 3),
                "low": round(float(row["low"]), 3),
                "prev_close": round(float(q.get("prev_close", row["close"])), 3),
                "pct_change": round(pct_chg, 2),
                "is_limit_up": bool(pct_chg >= lim),
                "is_limit_down": bool(pct_chg <= -lim),
                "is_watchlist": code in watchlist_codes,
            })

        if not seqs:
            return [], {}, active_date, ckpt_name, regime_info

        x_t = torch.from_numpy(np.stack(seqs, axis=0))
        with torch.no_grad():
            pa, pl = model(x_t)
            alphas = pa.numpy()
            probs = torch.sigmoid(pl).numpy()

        for i, m in enumerate(meta):
            m["pred_alpha"] = round(float(alphas[i]), 4)
            m["pred_prob"] = round(float(probs[i]), 4)

        meta.sort(key=lambda r: r["pred_alpha"], reverse=True)
        n_total = len(meta)
        by_code: Dict[str, Dict[str, Any]] = {}
        for idx, m in enumerate(meta, 1):
            m["rank"] = idx
            m["top_pct"] = round(idx / n_total * 100.0, 1)
            by_code[m["code"]] = m

        return meta, by_code, active_date, ckpt_name, regime_info

    @staticmethod
    def _calc_buy_fees(gross: float, cfg: HighFlyerV1Config) -> float:
        return max(gross * cfg.commission_rate, cfg.min_commission) + gross * cfg.transfer_fee_rate

    @staticmethod
    def _calc_sell_fees(gross: float, cfg: HighFlyerV1Config) -> float:
        return (
            max(gross * cfg.commission_rate, cfg.min_commission)
            + gross * cfg.transfer_fee_rate
            + gross * cfg.stamp_duty_rate
        )

    def _settle_t_plus_one(self, portfolio: Dict[str, Any], active_date: str) -> None:
        for pos in portfolio["positions"].values():
            if pos.get("last_settlement_date") != active_date:
                if pos.get("shares_frozen", 0) > 0:
                    pos["shares_available"] = pos.get("shares_available", 0) + pos["shares_frozen"]
                    pos["shares_frozen"] = 0
                if pos.get("entry_date") and pos["entry_date"] < active_date:
                    pos["holding_days"] = int(pos.get("holding_days", 0)) + 1
                pos["last_settlement_date"] = active_date

    def _refresh_positions_quotes(
        self,
        portfolio: Dict[str, Any],
        by_code: Dict[str, Dict[str, Any]],
        sp: Dict[str, Any],
    ) -> None:
        for code, pos in portfolio["positions"].items():
            bar = by_code.get(code)
            if not bar:
                continue
            cp = bar["close"]
            pos["last_price"] = cp
            pos["prev_close"] = bar["prev_close"]
            pos["pct_change"] = bar["pct_change"]
            pos["quote_date"] = bar["date"]
            pos["quote_time"] = bar["time"]
            pos["highest_price_seen"] = max(float(pos.get("highest_price_seen", cp)), bar["high"], cp)
            pos["current_rank"] = bar["rank"]
            pos["current_top_pct"] = bar["top_pct"]
            pos["pred_alpha"] = bar["pred_alpha"]
            pos["pred_prob"] = bar["pred_prob"]
            # Display trailing stop reference
            ep = float(pos.get("entry_price", cp))
            pk = float(pos.get("highest_price_seen", cp))
            if ep > 0 and (pk - ep) / ep >= float(sp["trailing_activate_pct"]):
                pos["trailing_stop_price"] = round(pk * (1.0 - float(sp["trailing_drawdown_pct"])), 3)
            else:
                is_20 = code.startswith(("300", "301", "688", "689"))
                eff_sl = min(0.12, float(sp["stop_loss_pct"]) * (1.25 if is_20 else 1.0))
                pos["trailing_stop_price"] = round(ep * (1.0 - eff_sl), 3)

    def _execute_sell(
        self,
        portfolio: Dict[str, Any],
        code: str,
        bar: Dict[str, Any],
        reason: str,
        cfg: HighFlyerV1Config,
        trade_events: List[Dict[str, Any]],
    ) -> None:
        pos = portfolio["positions"].pop(code)
        sell_shares = int(pos["shares_available"])
        exec_p = round(bar["close"] * (1.0 - cfg.slippage_pct), 3)
        gross = sell_shares * exec_p
        sell_fees = self._calc_sell_fees(gross, cfg)
        portfolio["cash"] = round(float(portfolio["cash"]) + gross - sell_fees, 2)

        entry_p = float(pos["entry_price"])
        entry_fees = float(pos.get("entry_buy_fees", 0.0))
        gross_pnl = (exec_p - entry_p) * sell_shares
        total_fees = entry_fees + sell_fees
        net_pnl = gross_pnl - total_fees
        cost_basis = sell_shares * entry_p
        ret_pct = (net_pnl / cost_basis * 100.0) if cost_basis > 0 else 0.0

        portfolio["realized_pnl"] = round(float(portfolio.get("realized_pnl", 0.0)) + net_pnl, 2)
        portfolio["total_fees"] = round(float(portfolio.get("total_fees", 0.0)) + sell_fees, 2)

        ev = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "date": bar["date"],
            "action": "SELL",
            "code": code,
            "name": pos["name"],
            "shares": sell_shares,
            "price": exec_p,
            "amount": round(gross, 2),
            "fees": round(sell_fees, 2),
            "net_pnl": round(net_pnl, 2),
            "return_pct": round(ret_pct, 2),
            "rank": bar["rank"],
            "pred_alpha": bar["pred_alpha"],
            "pred_prob": bar["pred_prob"],
            "reason": reason,
        }
        trade_events.append(ev)

        md = (
            f"- **卖出标的**：{pos['name']} (`{code}`)\n"
            f"- **成交数量 / 价格**：`{sell_shares}` 股 @ `¥{exec_p:.3f}`（成交额 `¥{gross:,.2f}`）\n"
            f"- **持仓天数 / 净盈亏**：{pos.get('holding_days', 1)} 天 | **`{net_pnl:+,.2f} 元 ({ret_pct:+.2f}%)`**\n"
            f"- **当前截面排名**：`#{bar['rank']}`（前 `{bar['top_pct']:.1f}%`，`α={bar['pred_alpha']:+.4f}`，`P={bar['pred_prob']:.4f}`）\n"
            f"- **触发原因**：{reason}"
        )
        send_wechat_message(f"🔴 卖出 {pos['name']}({code}) {ret_pct:+.2f}%", md, event_type="SELL")

    def run_scan(self, allow_trade: bool = True, allow_new_entries: bool = True, verify_today_quote: bool = False) -> Dict[str, Any]:
        """
        Execute live universe scoring + risk management + optional portfolio rotation.
        - `allow_trade=False`: refresh quotes & rankings only.
        - `allow_new_entries=False`: hourly risk guard only (SL/TP/Trailing exits, no new entries).
        - `allow_new_entries=True`: full rotation (exits + new entries into Top-K ranked stocks).
        """
        cfg = HighFlyerV1Config()
        with self._lock:
            portfolio = self.load_portfolio()
            sp = portfolio["strategy_params"]

            rankings, by_code, active_date, ckpt_name, regime_info = self._score_universe(sp.get("ckpt_mode", "prod_latest"))
            if not rankings:
                return {"skipped": True, "reason": "未能拉取到有效市场行情", "portfolio": self._build_summary(portfolio)}

            if verify_today_quote:
                today_str = datetime.now().strftime("%Y-%m-%d")
                if active_date != today_str:
                    return {
                        "skipped": True,
                        "reason": f"今日 ({today_str}) 非A股交易日或尚未开盘（最新数据日期 {active_date}）",
                        "portfolio": self._build_summary(portfolio),
                    }

            self._settle_t_plus_one(portfolio, active_date)
            self._refresh_positions_quotes(portfolio, by_code, sp)

            n_pool = len(rankings)
            trade_events: List[Dict[str, Any]] = []

            if allow_trade:
                # 1. Check exits (risk guards always active; rank rotation active on rebalance)
                to_sell: List[Tuple[str, str]] = []
                for code, pos in list(portfolio["positions"].items()):
                    if int(pos.get("shares_available", 0)) <= 0:
                        continue
                    bar = by_code.get(code)
                    if not bar or bar["is_limit_down"]:
                        continue

                    ep = float(pos["entry_price"])
                    cp = bar["close"]
                    pk = float(pos.get("highest_price_seen", cp))
                    gain = (cp - ep) / ep if ep > 0 else 0.0
                    peak_gain = (pk - ep) / ep if ep > 0 else 0.0
                    pullback = (pk - cp) / pk if pk > 0 else 0.0
                    hold_d = int(pos.get("holding_days", 0))

                    is_20 = code.startswith(("300", "301", "688", "689"))
                    eff_sl = min(0.12, float(sp["stop_loss_pct"]) * (1.25 if is_20 else 1.0))

                    if gain <= -eff_sl:
                        to_sell.append((code, f"硬止损触发 ({gain*100:.2f}% <= -{eff_sl*100:.1f}%)"))
                    elif gain >= float(sp["take_profit_pct"]):
                        to_sell.append((code, f"波段止盈触发 (+{gain*100:.2f}%)"))
                    elif peak_gain >= float(sp["trailing_activate_pct"]) and pullback >= float(sp["trailing_drawdown_pct"]):
                        to_sell.append((code, f"追踪保盈回撤触发 (峰值+{peak_gain*100:.1f}%, 回撤-{pullback*100:.1f}%)"))
                    elif allow_new_entries and hold_d >= int(sp["min_holding_days"]):
                        rank_cut = int(n_pool * float(sp["exit_rank_pct"]))
                        if bar["rank"] > rank_cut:
                            to_sell.append((code, f"模型截面排名跌出前{sp['exit_rank_pct']*100:.0f}% (#{bar['rank']}/{n_pool})"))
                        elif bar["pred_alpha"] < -0.02:
                            to_sell.append((code, f"模型预期Alpha转负 (α={bar['pred_alpha']:+.4f})"))
                        elif int(sp["max_holding_days"]) > 0 and hold_d >= int(sp["max_holding_days"]):
                            to_sell.append((code, f"持仓满{hold_d}个交易日到期换仓"))

                for code, reason in to_sell:
                    self._execute_sell(portfolio, code, by_code[code], reason, cfg, trade_events)

                # 2. Check new entries into Top-K ranked stocks (strictly capped <= 400,000 per stock)
                #    Apply MA20 market regime limit: when equal-weight index < MA20, cap new slots at bear_max_positions (default 2)
                if allow_new_entries:
                    max_pos = int(sp["max_positions"])
                    bull_ok = bool(regime_info.get("above_ma20", True))
                    if bool(sp.get("regime_ma20_enabled", True)) and not bull_ok:
                        effective_max_pos = min(max_pos, max(1, int(sp.get("bear_max_positions", 2))))
                    else:
                        effective_max_pos = max_pos
                    slots_free = max(0, effective_max_pos - len(portfolio["positions"]))
                    mv_now = sum(
                        p["shares_held"] * float(p.get("last_price", p["entry_price"]))
                        for p in portfolio["positions"].values()
                    )
                    total_equity = float(portfolio["cash"]) + mv_now
                    rank_entry_limit = max(15, int(n_pool * float(sp["entry_top_pct"])))
                    per_stock_cap = min(MAX_PER_STOCK_CASH, float(sp["max_per_stock_cash"]))

                    for bar in rankings:
                        if slots_free <= 0:
                            break
                        code = bar["code"]
                        if code in portfolio["positions"] or bar["is_limit_up"]:
                            continue
                        if bar["rank"] > rank_entry_limit:
                            break
                        if bar["pred_alpha"] < float(sp["min_entry_alpha"]) or bar["pred_prob"] < float(sp["min_entry_prob"]):
                            continue

                        budget = min(per_stock_cap, total_equity / max_pos, float(portfolio["cash"]) * 0.98)
                        exec_b = round(bar["close"] * (1.0 + cfg.slippage_pct), 3)
                        buy_shares = (int(budget / exec_b) // cfg.lot_size) * cfg.lot_size
                        if buy_shares < cfg.lot_size:
                            continue
                        gross_cost = buy_shares * exec_b
                        # Strict guard: single-stock allocation never exceeds 400,000 RMB
                        while gross_cost > per_stock_cap and buy_shares > cfg.lot_size:
                            buy_shares -= cfg.lot_size
                            gross_cost = buy_shares * exec_b

                        buy_fees = self._calc_buy_fees(gross_cost, cfg)
                        if gross_cost + buy_fees <= float(portfolio["cash"]) and gross_cost <= per_stock_cap:
                            portfolio["cash"] = round(float(portfolio["cash"]) - gross_cost - buy_fees, 2)
                            portfolio["total_fees"] = round(float(portfolio.get("total_fees", 0.0)) + buy_fees, 2)

                            portfolio["positions"][code] = {
                                "code": code,
                                "name": bar["name"],
                                "is_watchlist": bar["is_watchlist"],
                                "shares_held": buy_shares,
                                "shares_available": 0,
                                "shares_frozen": buy_shares,
                                "entry_price": exec_b,
                                "entry_buy_fees": round(buy_fees, 2),
                                "entry_cost": round(gross_cost, 2),
                                "entry_date": active_date,
                                "entry_rank": bar["rank"],
                                "entry_alpha": bar["pred_alpha"],
                                "entry_prob": bar["pred_prob"],
                                "current_rank": bar["rank"],
                                "current_top_pct": bar["top_pct"],
                                "pred_alpha": bar["pred_alpha"],
                                "pred_prob": bar["pred_prob"],
                                "highest_price_seen": bar["close"],
                                "last_price": bar["close"],
                                "prev_close": bar["prev_close"],
                                "pct_change": bar["pct_change"],
                                "quote_date": bar["date"],
                                "quote_time": bar["time"],
                                "last_settlement_date": active_date,
                                "holding_days": 0,
                                "trailing_stop_price": round(
                                    exec_b * (1.0 - min(0.12, float(sp["stop_loss_pct"]) * (1.25 if code.startswith(("300", "301", "688", "689")) else 1.0))),
                                    3,
                                ),
                            }
                            ev = {
                                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "date": active_date,
                                "action": "BUY",
                                "code": code,
                                "name": bar["name"],
                                "shares": buy_shares,
                                "price": exec_b,
                                "amount": round(gross_cost, 2),
                                "fees": round(buy_fees, 2),
                                "net_pnl": 0.0,
                                "return_pct": 0.0,
                                "rank": bar["rank"],
                                "pred_alpha": bar["pred_alpha"],
                                "pred_prob": bar["pred_prob"],
                                "reason": f"全池截面Top{bar['top_pct']:.1f}% (#{bar['rank']}/{n_pool})",
                            }
                            trade_events.append(ev)
                            slots_free -= 1

                            md = (
                                f"- **买入标的**：{bar['name']} (`{code}`){' ★自选' if bar['is_watchlist'] else ''}\n"
                                f"- **成交数量 / 价格**：`{buy_shares}` 股 @ `¥{exec_b:.3f}`（投入 `¥{gross_cost:,.2f}` ≤ ¥40万上限）\n"
                                f"- **模型评分**：全池排名 **`#{bar['rank']} / {n_pool}`**（前 `{bar['top_pct']:.1f}%`）| `α={bar['pred_alpha']:+.4f}` | `P={bar['pred_prob']:.4f}`\n"
                                f"- **初始硬止损参考**：`¥{portfolio['positions'][code]['trailing_stop_price']:.2f}`（严格 T+1 次日解锁）"
                            )
                            send_wechat_message(f"🟢 买入 {bar['name']}({code}) #{bar['rank']}", md, event_type="BUY")

                    portfolio["last_rebalance_date"] = active_date

            # Save top 35 + watchlist + held stocks in latest_rankings for fast UI display
            held_codes = set(portfolio["positions"].keys())
            saved_rows = [
                r for r in rankings
                if r["rank"] <= 40 or r["is_watchlist"] or r["code"] in held_codes
            ]
            portfolio["latest_rankings"] = saved_rows
            portfolio["latest_market_date"] = active_date
            portfolio["latest_pool_size"] = n_pool
            portfolio["latest_ckpt_name"] = ckpt_name
            portfolio["latest_regime"] = regime_info

            for ev in reversed(trade_events):
                portfolio["trades"].insert(0, ev)
            portfolio["trades"] = portfolio["trades"][:500]
            portfolio["last_hourly_check"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            portfolio["last_hourly_epoch"] = time.time()

            self.save_portfolio(portfolio)
            return {
                "skipped": False,
                "executed_trades": trade_events,
                "portfolio": self._build_summary(portfolio),
            }

    def _build_summary(self, portfolio: Dict[str, Any]) -> Dict[str, Any]:
        positions_list = []
        total_mv = 0.0
        for code, pos in portfolio.get("positions", {}).items():
            sh = int(pos.get("shares_held", 0))
            lp = float(pos.get("last_price", pos.get("entry_price", 0.0)))
            ep = float(pos.get("entry_price", lp))
            mv = round(sh * lp, 2)
            cost_val = round(sh * ep + float(pos.get("entry_buy_fees", 0.0)), 2)
            unreal_pnl = round(mv - cost_val, 2)
            unreal_pct = round(unreal_pnl / cost_val * 100.0, 2) if cost_val > 0 else 0.0
            total_mv += mv
            positions_list.append({
                **pos,
                "market_value": mv,
                "unrealized_pnl": unreal_pnl,
                "unrealized_pct": unreal_pct,
                "cap_usage_pct": round(cost_val / MAX_PER_STOCK_CASH * 100.0, 1),
            })

        positions_list.sort(key=lambda x: x["market_value"], reverse=True)
        init_cap = float(portfolio.get("initial_capital", INITIAL_CAPITAL))
        cash = round(float(portfolio.get("cash", init_cap)), 2)
        total_mv = round(total_mv, 2)
        total_eq = round(cash + total_mv, 2)
        total_pnl = round(total_eq - init_cap, 2)
        total_ret_pct = round(total_pnl / init_cap * 100.0, 2) if init_cap > 0 else 0.0

        now = datetime.now()
        last_epoch = float(portfolio.get("last_hourly_epoch", 0.0))
        next_min = max(0, int((last_epoch + 3600 - time.time()) / 60)) if last_epoch > 0 else 0
        sp = portfolio.get("strategy_params", self.default_strategy_params())
        regime = portfolio.get("latest_regime") or {"above_ma20": True, "bias_pct": 0.0, "date": ""}
        above_ma20 = bool(regime.get("above_ma20", True))
        ma20_on = bool(sp.get("regime_ma20_enabled", True))
        eff_max_pos = int(sp["max_positions"]) if (not ma20_on or above_ma20) else min(int(sp["max_positions"]), max(1, int(sp.get("bear_max_positions", 2))))

        return {
            "version": portfolio.get("version", "hf_v1_pool"),
            "created_at": portfolio.get("created_at", ""),
            "strategy_params": sp,
            "regime": {
                **regime,
                "enabled": ma20_on,
                "effective_max_positions": eff_max_pos,
            },
            "summary": {
                "initial_capital": init_cap,
                "cash": cash,
                "market_value": total_mv,
                "total_equity": total_eq,
                "total_pnl": total_pnl,
                "total_return_pct": total_ret_pct,
                "realized_pnl": round(float(portfolio.get("realized_pnl", 0.0)), 2),
                "total_fees": round(float(portfolio.get("total_fees", 0.0)), 2),
                "position_ratio_pct": round(total_mv / total_eq * 100.0, 2) if total_eq > 0 else 0.0,
                "holding_count": len(positions_list),
                "max_positions": int(sp["max_positions"]),
                "effective_max_positions": eff_max_pos,
                "regime_above_ma20": above_ma20,
                "regime_bias_pct": float(regime.get("bias_pct", 0.0)),
                "max_per_stock_cash": float(sp["max_per_stock_cash"]),
                "pool_size": int(portfolio.get("latest_pool_size", 0)),
                "market_date": portfolio.get("latest_market_date", ""),
                "ckpt_name": portfolio.get("latest_ckpt_name", ""),
            },
            "positions": positions_list,
            "latest_rankings": portfolio.get("latest_rankings", []),
            "trades": portfolio.get("trades", [])[:120],
            "daily_reports": portfolio.get("daily_reports", [])[:30],
            "scheduler": {
                "active": self._scheduler_thread is not None and self._scheduler_thread.is_alive(),
                "in_trading_hours": _is_a_share_trading_window(now),
                "server_time": now.strftime("%Y-%m-%d %H:%M:%S"),
                "last_hourly_check": portfolio.get("last_hourly_check", ""),
                "last_rebalance_date": portfolio.get("last_rebalance_date", ""),
                "last_daily_report_date": portfolio.get("last_daily_report_date", ""),
                "last_retrain_month": portfolio.get("last_retrain_month", now.strftime("%Y-%m")),
                "retrain_status": dict(self._retrain_status),
                "next_check_in_min": next_min if _is_a_share_trading_window(now) else None,
            },
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return self._build_summary(self.load_portfolio())

    def format_closing_table_markdown(self, summary_data: Dict[str, Any], report_date: str) -> str:
        s = summary_data["summary"]
        rg = summary_data.get("regime", {})
        if rg.get("enabled", True):
            rg_text = (
                f"多头 (MA20之上 {rg.get('bias_pct', 0.0):+.2f}% · 允许 {s.get('effective_max_positions', s['max_positions'])} 仓)"
                if rg.get("above_ma20", True)
                else f"防御 (跌破MA20 {rg.get('bias_pct', 0.0):+.2f}% · 限仓 {s.get('effective_max_positions', 1)} 只)"
            )
        else:
            rg_text = "关闭择时 (全天候满槽位)"
        lines = [
            f"### 🧠 幻方纯数据全池模拟盘闭市汇报（{report_date}）",
            "",
            f"- **模型权重**: `{s['ckpt_name']}` | **全池扫描**: {s['pool_size']} 只 (单股上限 ¥{s['max_per_stock_cash']:,.0f})",
            f"- **大盘均线择时**: {rg_text}",
            f"- **初始总资金**: ¥{s['initial_capital']:,.2f} → **当前总资产**: **¥{s['total_equity']:,.2f}**（持仓 ¥{s['market_value']:,.2f} / {s['position_ratio_pct']:.1f}% | 现金 ¥{s['cash']:,.2f}）",
            f"- **组合总盈亏**: **{'+' if s['total_pnl'] >= 0 else ''}¥{s['total_pnl']:,.2f} ({s['total_return_pct']:+.2f}%)** | 已实现 ¥{s['realized_pnl']:+,.2f}",
            "",
        ]
        if summary_data["positions"]:
            lines += [
                "#### 📌 当前持仓明细",
                "| 代码 | 名称 | 持股(可卖) | 成本价 | 现价 | 市值(¥) | 浮盈亏 | 全池排名 |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for r in summary_data["positions"]:
                lines.append(
                    f"| {r['code']} | {r['name']} | {r['shares_held']}({r['shares_available']}) | "
                    f"¥{r['entry_price']:.2f} | ¥{r['last_price']:.2f} | ¥{r['market_value']:,.0f} | "
                    f"{r['unrealized_pnl']:+,.0f} ({r['unrealized_pct']:+.2f}%) | #{r.get('current_rank', '-')} |"
                )
        else:
            lines.append("- **当前持仓**: 全空仓观望（现金 100%）")

        top5 = summary_data.get("latest_rankings", [])[:5]
        if top5:
            lines += [
                "",
                "#### 🏆 今日全池模型 Top 5 强股",
                "| 排名 | 代码 | 名称 | 收盘价 | 涨跌幅 | 预期Alpha | 跑赢概率 |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for r in top5:
                lines.append(
                    f"| #{r['rank']} | {r['code']} | {r['name']}{' ★' if r['is_watchlist'] else ''} | "
                    f"¥{r['close']:.2f} | {r['pct_change']:+.2f}% | {r['pred_alpha']:+.4f} | {r['pred_prob']:.4f} |"
                )
        return "\n".join(lines)

    def generate_daily_report(self, send_wechat: bool = True, verify_today_quote: bool = False) -> Dict[str, Any]:
        res = self.run_scan(allow_trade=False, allow_new_entries=False, verify_today_quote=verify_today_quote)
        if res.get("skipped"):
            return res

        with self._lock:
            portfolio = self.load_portfolio()
            summary_data = self._build_summary(portfolio)
            report_date = summary_data["summary"].get("market_date") or datetime.now().strftime("%Y-%m-%d")
            md_table = self.format_closing_table_markdown(summary_data, report_date)

            with open(LATEST_REPORT_MD, "w", encoding="utf-8") as f:
                f.write(md_table + "\n")

            rec = {
                "date": report_date,
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "summary": summary_data["summary"],
                "positions": summary_data["positions"],
                "markdown": md_table,
            }
            reports = [rp for rp in portfolio.get("daily_reports", []) if rp.get("date") != report_date]
            reports.insert(0, rec)
            portfolio["daily_reports"] = reports[:90]
            portfolio["last_daily_report_date"] = report_date
            self.save_portfolio(portfolio)

        if send_wechat:
            s = summary_data["summary"]
            title = f"📊 闭市 {report_date}：总资产 ¥{s['total_equity']:,.0f} ({s['total_return_pct']:+.2f}%)"
            send_wechat_message(title, md_table, event_type="DAILY_REPORT")

        return {"skipped": False, "report": rec, "portfolio": summary_data}

    def _keep_system_awake(self) -> None:
        if sys.platform == "win32":
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
            except Exception:
                pass

    def trigger_monthly_retrain(self, force: bool = False) -> Dict[str, Any]:
        """Launch non-blocking monthly rolling retrain + dated archive (`prod_YYYYMM` + `prod_latest`)."""
        if self._retrain_thread is not None and self._retrain_thread.is_alive():
            return {"started": False, "reason": "后台重训任务正在进行中"}

        now = datetime.now()
        ym = now.strftime("%Y-%m")
        with self._lock:
            p = self.load_portfolio()
            if not force and p.get("last_retrain_month") == ym:
                return {"started": False, "reason": f"本月 ({ym}) 已完成训练并归档"}

        def _worker():
            cfg = HighFlyerV1Config(epochs=20)
            self._retrain_status = {"running": True, "last_message": f"{ym} 月度自动重训开始，正在同步沪深300数据..."}
            try:
                watch_codes = [w["code"] for w in load_watchlist()]
                panel, _ = load_universe_panel(
                    universe_index=cfg.universe_index,
                    exclude_codes=watch_codes if cfg.exclude_watchlist_from_train else [],
                    start_date=cfg.train_start_date,
                    max_stocks=cfg.max_universe_stocks,
                    min_bars=cfg.min_stock_bars,
                )
                dataset = build_universe_dataset(
                    panel=panel,
                    seq_len=cfg.seq_len,
                    horizon=cfg.horizon,
                    z_norm_window=cfg.z_norm_window,
                    clip_z=cfg.clip_z,
                )
                fold = build_dynamic_prod_fold()
                self._retrain_status = {"running": True, "last_message": f"正在训练 {fold.name} ({fold.train_start}~{fold.train_end})..."}
                ckpt_dir = os.path.join(DATA_DIR, "checkpoints")
                res = train_single_fold(dataset, fold, cfg, checkpoint_dir=ckpt_dir, verbose=True)

                with self._lock:
                    self._model_cache.clear()
                    port = self.load_portfolio()
                    port["last_retrain_month"] = ym
                    self.save_portfolio(port)

                vm = res.get("best_val_metrics", {})
                msg = f"月度重训完成: {fold.name} (Val RankIC={vm.get('rank_ic', 0):+.4f}, Q5-Q1={vm.get('q5_q1_spread_pct', 0):+.2f}%)"
                self._retrain_status = {"running": False, "last_message": msg}
                send_wechat_message(
                    f"🧠 模型月度更新 {fold.name}",
                    f"- **新增归档权重**：`{fold.name}_{cfg.model_type}.pt`（已同步更新 `prod_latest`）\n"
                    f"- **训练窗口**：`{fold.train_start} ~ {fold.train_end}`（`{res['train_samples']:,}` 样本）\n"
                    f"- **验证窗口**：`{fold.val_start} ~ {fold.val_end}`（`{res['val_samples']:,}` 样本）\n"
                    f"- **最新验证指标**：`IC={vm.get('ic', 0):+.4f}` | `RankIC={vm.get('rank_ic', 0):+.4f}` | `5D Q5-Q1={vm.get('q5_q1_spread_pct', 0):+.2f}%`",
                    event_type="RETRAIN",
                )
            except Exception as e:
                self._retrain_status = {"running": False, "last_message": f"重训异常: {e}"}
                print(f"[PaperSchedulerHF] Monthly retrain failed: {e}")

        self._retrain_thread = threading.Thread(target=_worker, daemon=True, name="MonthlyRetrainHF")
        self._retrain_thread.start()
        return {"started": True, "message": f"已启动 {ym} 月度增量重训与版本归档任务"}

    def start_scheduler(self) -> None:
        if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
            return

        def _loop():
            print("[PaperSchedulerHF] Background 302-stock live monitor started (Port 5004).")
            self._keep_system_awake()
            while not self._stop_event.wait(30.0):
                try:
                    self._keep_system_awake()
                    now = datetime.now()
                    today_str = now.strftime("%Y-%m-%d")
                    ym = now.strftime("%Y-%m")
                    portfolio = self.load_portfolio()
                    sp = portfolio.get("strategy_params", {})

                    if _is_rebalance_window(now) and portfolio.get("last_rebalance_date") != today_str:
                        print(f"[PaperSchedulerHF] Running 14:50 tail-of-day full-pool rebalance at {now.strftime('%H:%M:%S')}...")
                        self.run_scan(allow_trade=True, allow_new_entries=True, verify_today_quote=True)
                    elif _is_a_share_trading_window(now):
                        last_epoch = float(portfolio.get("last_hourly_epoch", 0.0))
                        last_date = str(portfolio.get("last_hourly_check", ""))[:10]
                        if last_date != today_str or (time.time() - last_epoch) >= 3600:
                            print(f"[PaperSchedulerHF] Running hourly risk guard check at {now.strftime('%H:%M:%S')}...")
                            self.run_scan(allow_trade=True, allow_new_entries=False, verify_today_quote=True)
                    elif _is_after_market_close(now):
                        if portfolio.get("last_daily_report_date") != today_str:
                            print(f"[PaperSchedulerHF] Generating daily closing report for {today_str}...")
                            self.generate_daily_report(send_wechat=True, verify_today_quote=True)
                    elif sp.get("auto_monthly_retrain", True) and _is_last_weekend_of_month(now):
                        if portfolio.get("last_retrain_month") != ym:
                            print(f"[PaperSchedulerHF] Triggering end-of-month weekend retrain for {ym}...")
                            self.trigger_monthly_retrain(force=False)
                except Exception as e:
                    print(f"[PaperSchedulerHF] Loop error: {e}")

        self._scheduler_thread = threading.Thread(target=_loop, daemon=True, name="PaperTradingSchedulerHF")
        self._scheduler_thread.start()


paper_manager_hf = PaperTradingManagerHF()

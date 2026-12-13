"""
Flask Web Dashboard for High-Flyer Pure-Data Quantitative System (highflyer_v1).
Runs on port 5004 (isolated from swing_daily :5000, midfreq_t0 :5002, mean_revert :5003).
"""

import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from flask import Flask, jsonify, render_template, request

from config import SERVER_HOST, SERVER_PORT
from core.notifier import (
    load_notification_logs,
    load_wechat_config,
    save_wechat_config,
    send_wechat_message,
)
from core.paper_trader import paper_manager_hf

app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), "templates"),
)
paper_manager_hf.start_scheduler()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/paper/status", methods=["GET"])
def api_paper_status():
    return jsonify({
        "portfolio": paper_manager_hf.get_status(),
        "checkpoints": paper_manager_hf.list_checkpoints(),
        "wechat": load_wechat_config(),
        "notifications": load_notification_logs(limit=40),
    })


@app.route("/api/paper/retrain", methods=["POST"])
def api_paper_retrain():
    body = request.get_json(silent=True) or {}
    force = bool(body.get("force", True))
    res = paper_manager_hf.trigger_monthly_retrain(force=force)
    return jsonify({**res, "portfolio": paper_manager_hf.get_status()})


@app.route("/api/paper/scan", methods=["POST"])
def api_paper_scan():
    body = request.get_json(silent=True) or {}
    verify_today = bool(body.get("verify_today", False))
    res = paper_manager_hf.run_scan(allow_trade=False, allow_new_entries=False, verify_today_quote=verify_today)
    return jsonify(res)


@app.route("/api/paper/rebalance", methods=["POST"])
def api_paper_rebalance():
    body = request.get_json(silent=True) or {}
    verify_today = bool(body.get("verify_today", False))
    res = paper_manager_hf.run_scan(allow_trade=True, allow_new_entries=True, verify_today_quote=verify_today)
    return jsonify(res)


@app.route("/api/paper/report", methods=["POST"])
def api_paper_report():
    body = request.get_json(silent=True) or {}
    send_wc = bool(body.get("send_wechat", True))
    res = paper_manager_hf.generate_daily_report(send_wechat=send_wc, verify_today_quote=False)
    return jsonify({**res, "notifications": load_notification_logs(limit=40)})


@app.route("/api/paper/params", methods=["POST"])
def api_paper_params():
    body = request.get_json(silent=True) or {}
    portfolio = paper_manager_hf.update_strategy_params(body)
    return jsonify({"portfolio": portfolio})


@app.route("/api/paper/reset", methods=["POST"])
def api_paper_reset():
    portfolio = paper_manager_hf.reset_portfolio()
    return jsonify({"portfolio": portfolio})


@app.route("/api/wechat/config", methods=["POST"])
def api_wechat_config():
    body = request.get_json(silent=True) or {}
    cfg = save_wechat_config(body)
    return jsonify({"wechat": cfg})


@app.route("/api/wechat/test", methods=["POST"])
def api_wechat_test():
    res = send_wechat_message(
        "🔔 模拟盘微信推送测试成功",
        "这是一条来自 **幻方纯数据量化终端 (`http://127.0.0.1:5004`)** 的测试推送。\n\n"
        "- 共享资金池：**¥1,000,000**（单股上限 **¥400,000**）\n"
        "- 全池扫描：**302 只**（沪深300 + 9只自选股）",
        event_type="TEST",
    )
    return jsonify({"result": res, "notifications": load_notification_logs(limit=40)})

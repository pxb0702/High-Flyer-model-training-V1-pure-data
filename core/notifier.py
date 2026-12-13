"""
WeChat Notification Module for 幻方纯数据 (highflyer_v1) Live Portfolio Monitor.
Supports ServerChan, PushPlus, and WeCom Group Bot Webhook.
Auto-seeds initial config from mean_revert / swing_daily paper_config.json if available.
"""

from datetime import datetime
import json
import os
from typing import Any, Dict, List
import urllib.parse
import urllib.request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")
CONFIG_FILE = os.path.join(DATA_DIR, "paper_config.json")
LOG_FILE = os.path.join(DATA_DIR, "notification_logs.json")

SEED_CONFIG_FILES = [
    os.path.join(PARENT_DIR, "mean_revert", "data", "paper_config.json"),
    os.path.join(PARENT_DIR, "swing_daily", "data", "paper_config.json"),
    os.path.join(PARENT_DIR, "midfreq_t0", "data", "paper_config.json"),
]

DEFAULT_WECHAT_CONFIG = {
    "provider": "serverchan",
    "serverchan_key": "",
    "pushplus_token": "",
    "wecom_webhook": "",
    "enabled": True,
}

MESSAGE_PREFIX = "[幻方纯数据V1"


def _resolve_active_model_tag() -> str:
    """Resolve active model data tag (e.g. prod_202612 or fold3) for WeChat title."""
    ckpt_mode = "prod_latest"
    portfolio_file = os.path.join(DATA_DIR, "paper_portfolio.json")
    if os.path.exists(portfolio_file):
        try:
            with open(portfolio_file, "r", encoding="utf-8") as f:
                p = json.load(f)
            ckpt_mode = str((p.get("strategy_params") or {}).get("ckpt_mode") or "prod_latest")
        except Exception:
            pass

    reg_file = os.path.join(DATA_DIR, "checkpoints", "checkpoints_registry.json")
    if os.path.exists(reg_file):
        try:
            with open(reg_file, "r", encoding="utf-8") as f:
                reg = json.load(f)
            for item in reg:
                if item.get("tag") == ckpt_mode or item.get("short_alias") == ckpt_mode:
                    alias = str(item.get("alias_of") or "").strip()
                    return alias if alias else str(item.get("tag") or ckpt_mode)
        except Exception:
            pass
    return ckpt_mode


def _build_message_prefix() -> str:
    return f"[幻方纯数据V1+{_resolve_active_model_tag()}]"


def load_wechat_config() -> Dict[str, Any]:
    os.makedirs(DATA_DIR, exist_ok=True)
    cfg = dict(DEFAULT_WECHAT_CONFIG)
    if not os.path.exists(CONFIG_FILE):
        for seed_path in SEED_CONFIG_FILES:
            if os.path.exists(seed_path):
                try:
                    with open(seed_path, "r", encoding="utf-8") as f:
                        seed_cfg = json.load(f)
                    if isinstance(seed_cfg, dict):
                        cfg.update(seed_cfg)
                        with open(CONFIG_FILE, "w", encoding="utf-8") as out:
                            json.dump(cfg, out, ensure_ascii=False, indent=2)
                        return cfg
                except Exception:
                    pass

    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                cfg.update(saved)
        except Exception as e:
            print(f"[NotifierHF] Error reading {CONFIG_FILE}: {e}")
    return cfg


def save_wechat_config(updates: Dict[str, Any]) -> Dict[str, Any]:
    cfg = load_wechat_config()
    for k in ("provider", "serverchan_key", "pushplus_token", "wecom_webhook", "enabled"):
        if k in updates:
            val = updates[k]
            cfg[k] = val.strip() if isinstance(val, str) else val
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    return cfg


def load_notification_logs(limit: int = 50) -> List[Dict[str, Any]]:
    if not os.path.exists(LOG_FILE):
        return []
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            logs = json.load(f)
        if isinstance(logs, list):
            return logs[:limit]
    except Exception:
        pass
    return []


def _append_log(entry: Dict[str, Any]) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    logs = load_notification_logs(limit=200)
    logs.insert(0, entry)
    logs = logs[:200]
    try:
        with open(LOG_FILE, "w", encoding="utf-8") as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[NotifierHF] Error saving log: {e}")


def _post_json(url: str, payload: Dict[str, Any], timeout: float = 8.0) -> Dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json; charset=utf-8", "User-Agent": "HighFlyerV1/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))


def _post_form(url: str, payload: Dict[str, str], timeout: float = 8.0) -> Dict[str, Any]:
    data = urllib.parse.urlencode(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded; charset=utf-8", "User-Agent": "HighFlyerV1/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))


def send_wechat_message(title: str, markdown_content: str, event_type: str = "SIGNAL") -> Dict[str, Any]:
    cfg = load_wechat_config()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    provider = cfg.get("provider", "serverchan")
    clean_title = (title or "").strip()
    prefix = _build_message_prefix()
    tagged_title = clean_title if clean_title.startswith(MESSAGE_PREFIX) else f"{prefix} {clean_title}"

    if not cfg.get("enabled", True):
        res = {
            "timestamp": now_str,
            "event_type": event_type,
            "provider": provider,
            "title": tagged_title,
            "content": markdown_content,
            "status": "disabled",
            "detail": "微信推送开关已关闭，仅本地记录",
        }
        _append_log(res)
        return res

    status = "pending_key"
    detail = "尚未填写微信 SendKey / Token，已记录至本地通知历史"

    try:
        if provider == "serverchan":
            key = (cfg.get("serverchan_key") or "").strip()
            if key:
                resp = _post_form(
                    f"https://sctapi.ftqq.com/{key}.send",
                    {"title": tagged_title[:64], "desp": markdown_content},
                )
                if resp.get("code") == 0:
                    status, detail = "sent", "Server酱推送成功"
                else:
                    status, detail = "failed", f"Server酱返回异常: {resp.get('message', resp)}"
        elif provider == "pushplus":
            token = (cfg.get("pushplus_token") or "").strip()
            if token:
                resp = _post_json(
                    "https://www.pushplus.plus/send",
                    {"token": token, "title": tagged_title, "content": markdown_content, "template": "markdown"},
                )
                if resp.get("code") == 200:
                    status, detail = "sent", "PushPlus 推送成功"
                else:
                    status, detail = "failed", f"PushPlus 返回异常: {resp.get('msg', resp)}"
        elif provider == "wecom":
            webhook = (cfg.get("wecom_webhook") or "").strip()
            if webhook:
                resp = _post_json(
                    webhook,
                    {"msgtype": "markdown", "markdown": {"content": f"### {tagged_title}\n{markdown_content}"}},
                )
                if resp.get("errcode") == 0:
                    status, detail = "sent", "企业微信机器人推送成功"
                else:
                    status, detail = "failed", f"企业微信返回异常: {resp.get('errmsg', resp)}"
    except Exception as e:
        status, detail = "failed", f"网络请求失败: {e}"

    entry = {
        "timestamp": now_str,
        "event_type": event_type,
        "provider": provider,
        "title": tagged_title,
        "content": markdown_content,
        "status": status,
        "detail": detail,
    }
    _append_log(entry)
    return entry

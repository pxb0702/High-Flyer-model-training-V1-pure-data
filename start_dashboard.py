"""
Dashboard Launcher for 幻方纯数据全池量化终端 (highflyer_v1, Port 5004).
Usage: python highflyer_v1/start_dashboard.py
"""

import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SERVER_HOST, SERVER_PORT
from web.app import app

if __name__ == "__main__":
    print("\n" + "=" * 68)
    print("  🧠 幻方纯数据全池量化终端 (highflyer_v1 | Port 5004)")
    print(f"  🌐 Local URL: http://127.0.0.1:{SERVER_PORT}")
    print("  💰 Capital: ¥1,000,000 共享资金池 | 单股上限 ¥400,000 | 全池 302 股")
    print("=" * 68 + "\n")
    app.run(host=SERVER_HOST, port=SERVER_PORT, debug=False)

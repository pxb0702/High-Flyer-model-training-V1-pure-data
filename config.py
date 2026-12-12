"""
Configuration for High-Flyer Style Pure-Data Deep Learning Model V1 (highflyer_v1).
Zero manual trading indicator rules — end-to-end daily OHLCV sequence modeling
with cross-sectional excess return (IC-aware) supervision and strict A-share execution.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List


@dataclass
class HighFlyerV1Config:
    # Capital & Time Window
    initial_cash: float = 100_000.0        # RMB 100,000 per stock (9 stocks = RMB 900,000)
    train_start_date: str = "2018-01-01"   # Extended history for leak-free walk-forward
    eval_start_date: str = "2021-01-01"    # Aligned with swing_daily & mean_revert evaluation

    # Universe ("000300" = CSI 300, "000905" = CSI 500, "csi800" = CSI 300 + CSI 500)
    universe_index: str = "000300"
    exclude_watchlist_from_train: bool = True  # Double-OOS: watchlist stocks never seen in training
    max_universe_stocks: int = 300             # Cap for fast local sync; increase for larger pools

    # Pure-Data Sequence & Target Parameters
    seq_len: int = 30                      # Lookback window length (trading days)
    horizon: int = 5                       # Forward excess return prediction horizon (days)
    z_norm_window: int = 60                # Causal rolling robust normalization window
    clip_z: float = 5.0                    # Outlier clip threshold after normalization
    min_stock_bars: int = 120              # Minimum trading days required per training stock

    # Model Architecture ("gru_attn", "tcn", "transformer")
    model_type: str = "gru_attn"
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.25

    # Training Hyperparameters
    batch_dates: int = 16                  # Cross-sectional date batches per step
    epochs: int = 25
    lr: float = 8e-4
    weight_decay: float = 1e-3
    patience: int = 6
    seed: int = 42

    # A-Share Market Microstructure Rules (aligned with existing agents)
    lot_size: int = 100                    # Minimum order unit: 100 shares
    t_plus_one: bool = True                # Strict T+1 settlement rule
    max_position_pct: float = 0.95         # Max capital allocation per position
    auto_board_risk_scaling: bool = True   # Scale stops for 20% STAR(688)/ChiNext(300) boards

    # Costs & Slippage
    commission_rate: float = 0.0003        # 0.03% (万三)
    min_commission: float = 5.0            # Minimum 5 RMB per order
    stamp_duty_rate: float = 0.0005        # 0.05% sell-side stamp duty
    transfer_fee_rate: float = 0.00001     # 0.001% CSDC transfer fee
    slippage_pct: float = 0.0008           # 0.08% execution slippage

    # Model Signal Execution & Risk Guard
    entry_score_threshold: float = 0.54    # Buy when predicted probability >= threshold & alpha > 0
    entry_alpha_threshold: float = 0.0015  # Minimum predicted standardized excess alpha
    exit_score_threshold: float = 0.46     # Exit hysteresis threshold (prevents churn)
    min_holding_days: int = 1              # At least T+1
    max_holding_days: int = 15             # Capital recycling time-stop (0 disables)
    stop_loss_pct: float = 0.08            # Hard risk guard stop-loss
    take_profit_pct: float = 0.20          # Hard swing take-profit cap
    trailing_activate_pct: float = 0.08    # Activate trailing lock after +8%
    trailing_drawdown_pct: float = 0.05    # Trailing pullback tolerance from peak


SERVER_HOST = "0.0.0.0"
SERVER_PORT = 5004

DEFAULT_WATCHLIST: List[Dict[str, Any]] = [
    {
        "code": "002463",
        "name": "沪电股份",
        "market": "SZ",
        "desc": "PCB印制电路板龙头 | AI服务器高多层板及新能源汽车车载板核心供应商",
    },
    {
        "code": "688629",
        "name": "华丰科技",
        "market": "SH",
        "desc": "防务与通讯连接器龙头 | 高速背板连接器核心标的，深度受益算力基础设施",
    },
    {
        "code": "002475",
        "name": "立讯精密",
        "market": "SZ",
        "desc": "精密制造与消费电子龙头 | 苹果核心供应链，汽车线束与通信业务多轮驱动",
    },
    {
        "code": "600176",
        "name": "中国巨石",
        "market": "SH",
        "desc": "玻璃纤维全球绝对龙头 | 规模与成本壁垒极高，风电与高端复材需求支撑",
    },
    {
        "code": "600183",
        "name": "生益科技",
        "market": "SH",
        "desc": "覆铜板CCL全球领先 | 高频高速覆铜板技术领先，AI算力及通信升级受益",
    },
    {
        "code": "603986",
        "name": "兆易创新",
        "market": "SH",
        "desc": "存储芯片与MCU龙头 | NOR Flash全球前列，汽车级MCU与DRAM协同布局",
    },
    {
        "code": "601995",
        "name": "中金公司",
        "market": "SH",
        "desc": "头部投行券商旗舰 | 跨境业务与投资银行综合实力卓越，财富管理快速增长",
    },
    {
        "code": "688825",
        "name": "长鑫科技",
        "market": "SH",
        "desc": "存储芯片自主创新核心标的 | 国产DRAM存储产业链核心基石，成长空间广阔",
    },
    {
        "code": "600089",
        "name": "特变电工",
        "market": "SH",
        "desc": "输变电与多晶硅龙头 | 全球特高压核心设备供应商，兼具新能源与煤电双轮驱动",
    },
]

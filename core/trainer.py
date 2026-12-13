"""
IC-Aware Cross-Sectional Trainer & Purged Walk-Forward Engine (highflyer_v1).
Optimizes combined Huber + Daily Cross-Sectional Pearson IC + BCE loss,
with early stopping on Validation RankIC (Spearman).
"""

from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import json
import os
import random
import shutil
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import HighFlyerV1Config
from core.features import NUM_FEATURES, UniverseSampleIndex, build_stock_inference_sequences
from core.models import build_model


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _rank_1d_np(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def compute_cross_sectional_metrics(
    dates: np.ndarray,
    pred_alpha: np.ndarray,
    y_alpha: np.ndarray,
    y_excess_raw: np.ndarray,
) -> Dict[str, float]:
    """Compute daily cross-sectional Pearson IC, RankIC (Spearman), ICIR, and Q5-Q1 spread."""
    df = pd.DataFrame({
        "date": dates,
        "pred": pred_alpha,
        "y": y_alpha,
        "y_raw": y_excess_raw,
    })
    ics = []
    rank_ics = []
    spreads = []

    for _, grp in df.groupby("date", sort=False):
        if len(grp) < 15:
            continue
        p = grp["pred"].to_numpy(dtype=np.float64)
        y = grp["y"].to_numpy(dtype=np.float64)
        yr = grp["y_raw"].to_numpy(dtype=np.float64)
        if np.std(p) < 1e-8 or np.std(y) < 1e-8:
            continue

        ic = float(np.corrcoef(p, y)[0, 1])
        rp = _rank_1d_np(p)
        ry = _rank_1d_np(y)
        ric = float(np.corrcoef(rp, ry)[0, 1])
        if np.isfinite(ic):
            ics.append(ic)
        if np.isfinite(ric):
            rank_ics.append(ric)

        q_cnt = max(1, len(p) // 5)
        ord_idx = np.argsort(p)
        bot_ret = float(np.mean(yr[ord_idx[:q_cnt]]))
        top_ret = float(np.mean(yr[ord_idx[-q_cnt:]]))
        spreads.append(top_ret - bot_ret)

    mean_ic = float(np.mean(ics)) if ics else 0.0
    std_ic = float(np.std(ics)) if len(ics) > 1 else 1e-6
    mean_ric = float(np.mean(rank_ics)) if rank_ics else 0.0
    std_ric = float(np.std(rank_ics)) if len(rank_ics) > 1 else 1e-6
    mean_spread = float(np.mean(spreads)) * 100.0 if spreads else 0.0

    return {
        "ic": round(mean_ic, 5),
        "icir": round(mean_ic / (std_ic + 1e-6), 4),
        "rank_ic": round(mean_ric, 5),
        "rank_icir": round(mean_ric / (std_ric + 1e-6), 4),
        "q5_q1_spread_pct": round(mean_spread, 4),
        "n_dates": len(ics),
    }


def _gather_sequences(
    all_features: torch.Tensor,
    end_positions: torch.Tensor,
    seq_len: int,
) -> torch.Tensor:
    offsets = torch.arange(-seq_len + 1, 1, dtype=torch.long)
    idx_mat = end_positions.unsqueeze(1) + offsets.unsqueeze(0)
    return all_features[idx_mat]  # [B, seq_len, F]


def _build_date_batches(
    sample_indices: np.ndarray,
    dates: np.ndarray,
    batch_dates: int,
    shuffle: bool = True,
) -> List[Tuple[np.ndarray, List[int]]]:
    """Group sample indices into batches of complete trading-day cross-sections."""
    sub_dates = dates[sample_indices]
    df_idx = pd.DataFrame({"idx": sample_indices, "date": sub_dates})
    date_groups = [grp["idx"].to_numpy(dtype=np.int64) for _, grp in df_idx.groupby("date", sort=True)]
    if shuffle:
        random.shuffle(date_groups)

    batches = []
    for i in range(0, len(date_groups), batch_dates):
        chunk = date_groups[i : i + batch_dates]
        flat_idx = np.concatenate(chunk, axis=0)
        sizes = [len(g) for g in chunk]
        batches.append((flat_idx, sizes))
    return batches


def _ic_aware_loss(
    pred_alpha: torch.Tensor,
    pred_logit: torch.Tensor,
    y_alpha: torch.Tensor,
    y_dir: torch.Tensor,
    group_sizes: List[int],
) -> torch.Tensor:
    loss_huber = F.huber_loss(pred_alpha, y_alpha, delta=1.0)
    loss_bce = F.binary_cross_entropy_with_logits(pred_logit, y_dir)

    # Cross-sectional Pearson IC loss computed per trading date
    ic_losses = []
    pos = 0
    for sz in group_sizes:
        if sz >= 12:
            p_g = pred_alpha[pos : pos + sz]
            y_g = y_alpha[pos : pos + sz]
            p_c = p_g - p_g.mean()
            y_c = y_g - y_g.mean()
            denom = torch.sqrt(torch.sum(p_c * p_c) * torch.sum(y_c * y_c) + 1e-8)
            ic = torch.sum(p_c * y_c) / denom
            ic_losses.append(1.0 - ic)
        pos += sz

    loss_ic = torch.stack(ic_losses).mean() if ic_losses else torch.tensor(0.0, device=pred_alpha.device)
    return 0.40 * loss_huber + 0.40 * loss_ic + 0.20 * loss_bce


@dataclass
class FoldSpec:
    name: str
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    oos_start: str
    oos_end: str


DEFAULT_WALKFORWARD_FOLDS: List[FoldSpec] = [
    FoldSpec("fold1_2021_2022", "2018-01-01", "2020-09-30", "2020-10-01", "2020-12-20", "2021-01-01", "2022-12-31"),
    FoldSpec("fold2_2023_2024", "2018-01-01", "2022-06-30", "2022-07-01", "2022-12-20", "2023-01-01", "2024-12-31"),
    FoldSpec("fold3_2025_2026", "2018-01-01", "2024-06-30", "2024-07-01", "2024-12-20", "2025-01-01", "2026-12-31"),
]

PROD_LATEST_FOLD = FoldSpec(
    name="prod_202612",
    train_start="2018-01-01",
    train_end="2026-06-30",
    val_start="2026-07-01",
    val_end="2026-12-01",
    oos_start="2026-12-12",
    oos_end="2028-12-31",
)


def build_dynamic_prod_fold(as_of_date: Optional[str] = None) -> FoldSpec:
    """
    Dynamically build a purged monthly production FoldSpec anchored to `as_of_date`:
    - Val window: ~5 months ending 10 calendar days before `as_of_date` (strict >= 5-day label purge)
    - Train window: 2018-01-01 up to the day before Val start
    - Versioned tag: `prod_YYYYMM` (e.g., `prod_202612`, `prod_202701`)
    """
    ref_dt = datetime.strptime(as_of_date, "%Y-%m-%d") if as_of_date else datetime.now()
    val_end_dt = ref_dt - timedelta(days=10)
    val_start_dt = val_end_dt - timedelta(days=155)
    train_end_dt = val_start_dt - timedelta(days=1)
    tag = f"prod_{ref_dt.strftime('%Y%m')}"
    return FoldSpec(
        name=tag,
        train_start="2018-01-01",
        train_end=train_end_dt.strftime("%Y-%m-%d"),
        val_start=val_start_dt.strftime("%Y-%m-%d"),
        val_end=val_end_dt.strftime("%Y-%m-%d"),
        oos_start=ref_dt.strftime("%Y-%m-%d"),
        oos_end=(ref_dt + timedelta(days=730)).strftime("%Y-%m-%d"),
    )


def sync_checkpoints_registry(checkpoint_dir: str) -> List[Dict]:
    """Scan all .pt checkpoints in `checkpoint_dir` and maintain `checkpoints_registry.json`."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    registry_path = os.path.join(checkpoint_dir, "checkpoints_registry.json")
    entries: List[Dict] = []

    for fname in sorted(os.listdir(checkpoint_dir)):
        if not fname.endswith(".pt"):
            continue
        fpath = os.path.join(checkpoint_dir, fname)
        try:
            ckpt = torch.load(fpath, map_location="cpu", weights_only=False)
            fold = ckpt.get("fold", {})
            val_m = ckpt.get("val_metrics", {})
            cfg = ckpt.get("config", {})
            mtype = cfg.get("model_type", "gru_attn")
            tag = fname.replace(f"_{mtype}.pt", "").replace(".pt", "")
            # Normalize fold1_2021_2022 -> fold1 etc. for short alias
            short_alias = tag.split("_")[0] if tag.startswith("fold") else tag
            mtime_str = datetime.fromtimestamp(os.path.getmtime(fpath)).strftime("%Y-%m-%d %H:%M:%S")
            entries.append({
                "tag": tag,
                "short_alias": short_alias,
                "filename": fname,
                "model_type": mtype,
                "alias_of": ckpt.get("alias_of", ""),
                "train_start": fold.get("train_start", ""),
                "train_end": fold.get("train_end", ""),
                "val_start": fold.get("val_start", ""),
                "val_end": fold.get("val_end", ""),
                "oos_start": fold.get("oos_start", ""),
                "val_ic": val_m.get("ic", 0.0),
                "val_rank_ic": val_m.get("rank_ic", 0.0),
                "q5_q1_spread_pct": val_m.get("q5_q1_spread_pct", 0.0),
                "updated_at": ckpt.get("created_at", mtime_str),
            })
        except Exception:
            continue

    # Sort nicely: prod_latest first, then prod_YYYYMM desc, then fold3/2/1 desc
    def _sort_key(e: Dict):
        t = e["tag"]
        if t == "prod_latest":
            return (0, "")
        if t.startswith("prod_"):
            return (1, f"~{t}")  # reverse lexical via prefix trick below
        return (2, t)

    entries.sort(key=lambda e: (
        0 if e["tag"] == "prod_latest" else (1 if e["tag"].startswith("prod_") else 2),
        -(int("".join(filter(str.isdigit, e["tag"])) or 0)) if e["tag"].startswith("prod_") else e["tag"],
    ))

    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)
    return entries


def _predict_dataset_indices(
    model: nn.Module,
    dataset: UniverseSampleIndex,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds_alpha = []
    preds_prob = []
    with torch.no_grad():
        for i in range(0, len(indices), batch_size):
            batch_idx = torch.tensor(indices[i : i + batch_size], dtype=torch.long)
            end_pos = dataset.global_end_pos[batch_idx]
            bx = _gather_sequences(dataset.all_features, end_pos, dataset.seq_len).to(device)
            pa, pl = model(bx)
            preds_alpha.append(pa.cpu().numpy())
            preds_prob.append(torch.sigmoid(pl).cpu().numpy())
    return np.concatenate(preds_alpha), np.concatenate(preds_prob)


def train_single_fold(
    dataset: UniverseSampleIndex,
    fold: FoldSpec,
    config: HighFlyerV1Config,
    checkpoint_dir: str,
    verbose: bool = True,
) -> Dict:
    """Train one walk-forward fold with early stopping on Validation RankIC."""
    set_seed(config.seed)
    device = torch.device("cpu")

    dates = dataset.dates
    train_idx = np.where((dates >= fold.train_start) & (dates <= fold.train_end))[0]
    val_idx = np.where((dates >= fold.val_start) & (dates <= fold.val_end))[0]

    if len(train_idx) < 500 or len(val_idx) < 100:
        raise ValueError(f"Fold {fold.name} insufficient samples: train={len(train_idx)}, val={len(val_idx)}")

    model = build_model(
        model_type=config.model_type,
        num_features=NUM_FEATURES,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        seq_len=config.seq_len,
        dropout=config.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=config.lr * 0.1)

    best_score = -1e9
    best_state = None
    best_metrics = {}
    no_improve = 0
    history = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        batches = _build_date_batches(train_idx, dates, batch_dates=config.batch_dates, shuffle=True)
        epoch_loss = 0.0
        n_batches = 0

        for flat_idx, sizes in batches:
            idx_t = torch.tensor(flat_idx, dtype=torch.long)
            end_pos = dataset.global_end_pos[idx_t]
            bx = _gather_sequences(dataset.all_features, end_pos, dataset.seq_len).to(device)
            by_a = dataset.y_alpha[idx_t].to(device)
            by_d = dataset.y_dir[idx_t].to(device)

            optimizer.zero_grad()
            pa, pl = model(bx)
            loss = _ic_aware_loss(pa, pl, by_a, by_d, sizes)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        # Validation evaluation
        val_pred_a, _ = _predict_dataset_indices(model, dataset, val_idx, device)
        val_m = compute_cross_sectional_metrics(
            dates=dates[val_idx],
            pred_alpha=val_pred_a,
            y_alpha=dataset.y_alpha[val_idx].numpy(),
            y_excess_raw=dataset.y_excess_raw[val_idx].numpy(),
        )
        avg_loss = epoch_loss / max(1, n_batches)
        score = val_m["rank_ic"] + 0.5 * val_m["ic"]

        history.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            **{f"val_{k}": v for k, v in val_m.items()},
        })

        if score > best_score:
            best_score = score
            best_metrics = dict(val_m)
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (epoch == 1 or epoch % 5 == 0 or no_improve == 0):
            print(
                f"  [{fold.name}] Ep {epoch:02d}/{config.epochs} | Loss={avg_loss:.4f} "
                f"| Val IC={val_m['ic']:+.4f} | RankIC={val_m['rank_ic']:+.4f} "
                f"| Q5-Q1={val_m['q5_q1_spread_pct']:+.2f}%",
                flush=True,
            )

        if no_improve >= config.patience:
            if verbose:
                print(
                    f"  [{fold.name}] Early stopping at epoch {epoch} (best Val RankIC={best_metrics.get('rank_ic', 0):+.4f})",
                    flush=True,
                )
            break

    os.makedirs(checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(checkpoint_dir, f"{fold.name}_{config.model_type}.pt")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload = {
        "model_state": best_state,
        "config": asdict(config),
        "fold": asdict(fold),
        "val_metrics": best_metrics,
        "created_at": now_str,
    }
    torch.save(payload, ckpt_path)

    if fold.name.startswith("prod_") and fold.name != "prod_latest":
        latest_path = os.path.join(checkpoint_dir, f"prod_latest_{config.model_type}.pt")
        latest_payload = dict(payload)
        latest_payload["alias_of"] = fold.name
        torch.save(latest_payload, latest_path)

    sync_checkpoints_registry(checkpoint_dir)

    return {
        "fold": fold.name,
        "checkpoint": ckpt_path,
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "best_val_metrics": best_metrics,
        "history": history,
    }


def predict_watchlist_walkforward(
    watchlist_dfs: Dict[str, pd.DataFrame],
    fold_results: List[Dict],
    config: HighFlyerV1Config,
) -> Dict[str, pd.DataFrame]:
    """
    Generate 100% leak-free OOS predictions for each watchlist stock across 2021~2026
    by matching each date strictly to its corresponding Walk-Forward fold checkpoint.
    """
    device = torch.device("cpu")
    loaded_models: List[Tuple[FoldSpec, nn.Module]] = []

    for res in fold_results:
        ckpt = torch.load(res["checkpoint"], map_location=device, weights_only=False)
        fold_spec = FoldSpec(**ckpt["fold"])
        model = build_model(
            model_type=config.model_type,
            num_features=NUM_FEATURES,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            seq_len=config.seq_len,
            dropout=config.dropout,
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        loaded_models.append((fold_spec, model))

    out_dfs: Dict[str, pd.DataFrame] = {}
    for code, df in watchlist_dfs.items():
        if df is None or len(df) < 40:
            continue
        work = df.copy().reset_index(drop=True)
        work["pred_alpha"] = np.nan
        work["pred_prob"] = np.nan
        work["oos_fold"] = ""

        seqs, idxs = build_stock_inference_sequences(
            work,
            seq_len=config.seq_len,
            z_norm_window=config.z_norm_window,
            clip_z=config.clip_z,
        )
        if len(seqs) == 0:
            out_dfs[code] = work
            continue

        bar_dates = pd.to_datetime(work.loc[idxs, "date"]).dt.strftime("%Y-%m-%d").to_numpy()

        with torch.no_grad():
            for fold_spec, model in loaded_models:
                mask = (bar_dates >= fold_spec.oos_start) & (bar_dates <= fold_spec.oos_end)
                if not np.any(mask):
                    continue
                bx = seqs[mask].to(device)
                pa, pl = model(bx)
                target_rows = idxs[mask]
                work.loc[target_rows, "pred_alpha"] = pa.cpu().numpy()
                work.loc[target_rows, "pred_prob"] = torch.sigmoid(pl).cpu().numpy()
                work.loc[target_rows, "oos_fold"] = fold_spec.name

        out_dfs[code] = work

    return out_dfs

"""
PyTorch Sequence Neural Architectures for High-Flyer Style Pure-Data Modeling V1.
Supports:
- HighFlyerGRUAttn (default): Input Stem -> Multi-Layer GRU -> Temporal Self-Attention + Last-Step Residual -> Dual Head
- HighFlyerTCN: Causal Dilated 1D ConvNet with Residual Blocks -> Dual Head
- HighFlyerTransformer: Causal Transformer Encoder with Learnable Positional Encoding -> Dual Head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualAlphaHead(nn.Module):
    """Predicts standardized cross-sectional expected alpha & outperformance logit."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.25):
        super().__init__()
        self.shared = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.alpha_head = nn.Linear(hidden_dim, 1)
        self.prob_head = nn.Linear(hidden_dim, 1)

    def forward(self, h: torch.Tensor):
        z = self.shared(h)
        alpha = self.alpha_head(z).squeeze(-1)
        logit = self.prob_head(z).squeeze(-1)
        return alpha, logit


class HighFlyerGRUAttn(nn.Module):
    """GRU + Additive Temporal Attention + Last-Step Skip Connection."""

    def __init__(self, num_features: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.head = DualAlphaHead(hidden_dim * 2, hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor):
        # x: [B, L, F]
        h = self.stem(x)
        seq_out, _ = self.gru(h)  # [B, L, H]
        attn_w = F.softmax(self.attn_proj(seq_out), dim=1)  # [B, L, 1]
        ctx = torch.sum(attn_w * seq_out, dim=1)            # [B, H]
        last = seq_out[:, -1, :]                            # [B, H]
        rep = torch.cat([ctx, last], dim=-1)                # [B, 2H]
        return self.head(rep)


class CausalConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.2):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=self.pad)
        self.norm1 = nn.GroupNorm(1, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=self.pad)
        self.norm2 = nn.GroupNorm(1, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L]
        out = self.conv1(x)
        if self.pad > 0:
            out = out[:, :, :-self.pad]
        out = F.gelu(self.norm1(out))
        out = self.drop(out)

        out = self.conv2(out)
        if self.pad > 0:
            out = out[:, :, :-self.pad]
        out = F.gelu(self.norm2(out))
        return x + self.drop(out)


class HighFlyerTCN(nn.Module):
    """Causal Dilated Temporal Convolutional Network."""

    def __init__(self, num_features: int, hidden_dim: int = 64, num_layers: int = 3, dropout: float = 0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            CausalConvBlock(hidden_dim, kernel_size=3, dilation=2 ** i, dropout=dropout * 0.5)
            for i in range(max(2, num_layers))
        ])
        self.head = DualAlphaHead(hidden_dim * 2, hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor):
        h = self.stem(x).transpose(1, 2)  # [B, H, L]
        for blk in self.blocks:
            h = blk(h)
        last = h[:, :, -1]
        mean_pool = h.mean(dim=-1)
        return self.head(torch.cat([mean_pool, last], dim=-1))


class HighFlyerTransformer(nn.Module):
    """Causal Sequence Transformer Encoder."""

    def __init__(self, num_features: int, hidden_dim: int = 64, num_layers: int = 2, seq_len: int = 30, dropout: float = 0.25):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, hidden_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = DualAlphaHead(hidden_dim * 2, hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor):
        b, l, _ = x.shape
        h = self.stem(x) + self.pos_emb[:, :l, :]
        mask = torch.triu(torch.ones(l, l, device=x.device, dtype=torch.bool), diagonal=1)
        out = self.encoder(h, mask=mask)
        return self.head(torch.cat([out.mean(dim=1), out[:, -1, :]], dim=-1))


def build_model(
    model_type: str,
    num_features: int,
    hidden_dim: int = 64,
    num_layers: int = 2,
    seq_len: int = 30,
    dropout: float = 0.25,
) -> nn.Module:
    mtype = model_type.lower().strip()
    if mtype == "gru_attn":
        return HighFlyerGRUAttn(num_features, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)
    if mtype == "tcn":
        return HighFlyerTCN(num_features, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)
    if mtype == "transformer":
        return HighFlyerTransformer(num_features, hidden_dim=hidden_dim, num_layers=num_layers, seq_len=seq_len, dropout=dropout)
    raise ValueError(f"Unsupported model_type: {model_type}")

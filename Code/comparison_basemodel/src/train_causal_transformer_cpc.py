#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Size- and Causality-Matched Baseline: 6-Layer Causal Transformer trained with
Multi-Horizon Intra-Utterance CPC (InfoNCE) on LibriSpeech 10h / TIMIT fbank.

Designed to match HCP E-prop 6L512 on:
  - Input features : 123-dim fbank (100 Hz) via Code/HP_E-prop/src_cpc/dataset.py
  - Training data  : LibriSpeech 10h (or TIMIT)
  - Model capacity : ~1.63M encoder params (6 layers, d_model=160, nhead=4, d_ff=512)
                     matching HCP 6L512 effective non-zero params (~1.53M)
  - Causality      : Strictly causal sliding-window Self-Attention (left context 5.0 s)
  - Objective      : Cosine-similarity InfoNCE with intra-utterance negatives
                     (tau=0.1, neg_intra=32, guard=4, horizons=4..32 frames [40..320 ms])
  - Difference     : Continuous ANN + Self-Attention + Global Backpropagation (AdamW)

Usage:
    python3 Code/comparison_basemodel/src/train_causal_transformer_cpc.py \
        --data_dir Code/HP_E-prop/data/processed/librispeech_10h \
        --hpeprop_dir Code/HP_E-prop \
        --save_dir Code/comparison_basemodel/runs/causal_transformer_6L160_libri_10h_cpc \
        --epochs 20 --batch_size 32 --lr 3e-4 --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Config & Model Definition
# =============================================================================
@dataclass
class CausalTransformerCPCConfig:
    n_in: int = 123
    n_layers: int = 6
    d_model: int = 160
    nhead: int = 4
    dim_feedforward: int = 512
    dropout: float = 0.1
    max_ctx_frames: int = 500          # 5.0 s causal attention window at 100 Hz
    max_pos_len: int = 4096            # up to 40.96 s at 100 Hz
    cpc_horizons: Tuple[int, ...] = (4, 8, 12, 16, 24, 32)
    cpc_temperature: float = 0.1
    cpc_neg_intra: int = 32
    cpc_neg_guard: int = 4

    @classmethod
    def from_dict(cls, d: Dict) -> "CausalTransformerCPCConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "cpc_horizons" in valid and isinstance(valid["cpc_horizons"], list):
            valid["cpc_horizons"] = tuple(int(x) for x in valid["cpc_horizons"])
        return cls(**valid)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        if t > self.pe.size(1):
            raise ValueError(f"Sequence length {t} exceeds max_pos_len={self.pe.size(1)}")
        return x + self.pe[:, :t, :]


class CausalTransformerBlock(nn.Module):
    """Pre-LN Transformer block with strictly causal sliding-window Self-Attention."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert d_model % nhead == 0, f"d_model ({d_model}) must be divisible by nhead ({nhead})"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = dropout
        self.resid_dropout = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D), attn_mask: (1, 1, T, T) bool (True = allowed)
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each: (B, T, H, Dh)
        q = q.transpose(1, 2)        # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        drop_p = self.attn_dropout if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.resid_dropout(self.out_proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x


class CausalTransformerCPC(nn.Module):
    def __init__(self, cfg: CausalTransformerCPCConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_proj = nn.Sequential(
            nn.Linear(cfg.n_in, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
        )
        self.pos_enc = SinusoidalPositionalEncoding(cfg.d_model, max_len=cfg.max_pos_len)
        self.in_drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([
            CausalTransformerBlock(
                d_model=cfg.d_model,
                nhead=cfg.nhead,
                dim_feedforward=cfg.dim_feedforward,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.n_layers)
        ])
        self.final_norm = nn.LayerNorm(cfg.d_model)

        # Multi-horizon CPC linear predictors: h_L[t] -> predicted x[t + k] (123-dim)
        self.pred_heads = nn.ModuleList([
            nn.Linear(cfg.d_model, cfg.n_in, bias=False)
            for _ in cfg.cpc_horizons
        ])

    def count_encoder_params(self) -> int:
        enc_modules = [self.input_proj, self.blocks, self.final_norm]
        return sum(p.numel() for m in enc_modules for p in m.parameters())

    def count_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _build_causal_window_mask(self, T: int, device: torch.device) -> torch.Tensor:
        """
        Boolean mask (1, 1, T, T) where True means query t may attend to key s:
          0 <= t - s < max_ctx_frames
        Because s == t is always True, padded right-hand positions never cause NaN,
        and valid positions strictly attend only to valid past/present frames.
        """
        idx = torch.arange(T, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # diff[t, s] = t - s
        mask = (diff >= 0) & (diff < self.cfg.max_ctx_frames)
        return mask.unsqueeze(0).unsqueeze(0)

    def encode(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Args:
            x: (B, T, n_in) float32
        Returns:
            layer_outputs: list of n_layers tensors, each (B, T, d_model)
        """
        T = x.size(1)
        attn_mask = self._build_causal_window_mask(T, x.device)
        h = self.in_drop(self.pos_enc(self.input_proj(x)))
        layer_outputs: List[torch.Tensor] = []
        for idx, block in enumerate(self.blocks):
            h = block(h, attn_mask)
            if idx == len(self.blocks) - 1:
                layer_outputs.append(self.final_norm(h))
            else:
                layer_outputs.append(h)
        return layer_outputs

    def compute_cpc_loss(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        h_top: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Cosine-similarity InfoNCE loss with intra-utterance negatives and guard band.
        """
        B, T, _ = x.shape
        device = x.device
        tau = self.cfg.cpc_temperature
        neg_n = self.cfg.cpc_neg_intra
        guard = self.cfg.cpc_neg_guard

        total_loss = torch.tensor(0.0, device=device)
        total_acc = 0.0
        n_valid_terms = 0
        per_h_acc: Dict[str, float] = {}

        # Pre-normalize targets across feature dim
        x_norm = F.normalize(x, dim=-1, eps=1e-8)

        for h_idx, k in enumerate(self.cfg.cpc_horizons):
            preds_all = F.normalize(self.pred_heads[h_idx](h_top), dim=-1, eps=1e-8)
            h_loss_sum = torch.tensor(0.0, device=device)
            h_acc_sum = 0.0
            h_cnt = 0

            for b in range(B):
                L_b = int(lengths[b].item())
                if L_b <= k + 2 * guard + 2:
                    continue
                M = L_b - k
                t_pos = torch.arange(k, L_b, device=device)  # (M,)
                lo = torch.clamp(t_pos - guard, min=0)
                hi = torch.clamp(t_pos + guard + 1, max=L_b)
                excl_len = hi - lo
                avail = L_b - excl_len  # (M,) >= 1

                # Vectorized uniform sampling outside [lo, hi)
                u = torch.rand((M, neg_n), device=device)
                neg_idx = (u * avail.unsqueeze(1).float()).long()
                neg_idx = torch.where(neg_idx >= lo.unsqueeze(1), neg_idx + excl_len.unsqueeze(1), neg_idx)
                neg_idx = neg_idx.clamp(max=L_b - 1)

                pred_b = preds_all[b, :M]          # (M, D)
                tgt_b = x_norm[b, :L_b]            # (L_b, D)
                pos_sim = (pred_b * tgt_b[t_pos]).sum(dim=-1, keepdim=True)  # (M, 1)
                neg_sim = torch.einsum("md,mnd->mn", pred_b, tgt_b[neg_idx])  # (M, neg_n)

                logits = torch.cat([pos_sim, neg_sim], dim=-1) / tau          # (M, 1 + neg_n)
                labels = torch.zeros(M, dtype=torch.long, device=device)
                loss_b = F.cross_entropy(logits, labels)
                acc_b = float((logits.argmax(dim=-1) == 0).float().mean().item())

                h_loss_sum = h_loss_sum + loss_b
                h_acc_sum += acc_b
                h_cnt += 1

            if h_cnt > 0:
                total_loss = total_loss + (h_loss_sum / h_cnt)
                acc_k = h_acc_sum / h_cnt
                total_acc += acc_k
                n_valid_terms += 1
                per_h_acc[f"acc_k{k}"] = acc_k

        if n_valid_terms > 0:
            total_loss = total_loss / n_valid_terms
            mean_acc = total_acc / n_valid_terms
        else:
            mean_acc = 0.0

        metrics = {"loss": float(total_loss.item()), "acc": mean_acc, **per_h_acc}
        return total_loss, metrics


# =============================================================================
# 2. Training & Evaluation Loop
# =============================================================================
def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: CausalTransformerCPC,
    loader,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    grad_clip: float = 1.0,
    log_every: int = 50,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    loss_sum = 0.0
    acc_sum = 0.0
    n_batches = 0
    t0 = time.time()

    context_mgr = torch.enable_grad() if is_train else torch.no_grad()
    with context_mgr:
        for b_idx, batch in enumerate(loader, start=1):
            feats = batch["features"].to(device, non_blocking=True)
            lengths = batch["input_lengths"].to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            layer_outs = model.encode(feats)
            loss, metrics = model.compute_cpc_loss(feats, lengths, layer_outs[-1])

            if is_train:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            loss_sum += metrics["loss"]
            acc_sum += metrics["acc"]
            n_batches += 1

            if is_train and (b_idx % log_every == 0 or b_idx == len(loader)):
                elapsed = time.time() - t0
                print(
                    f"    [{b_idx:04d}/{len(loader):04d}] ({elapsed/b_idx:.2f}s/b) "
                    f"| Loss: {metrics['loss']:.4f} | Acc: {metrics['acc']*100:.1f}%"
                )

    return {
        "loss": loss_sum / max(n_batches, 1),
        "acc": acc_sum / max(n_batches, 1),
        "elapsed_sec": time.time() - t0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train size- and causality-matched Causal Transformer-CPC.")
    parser.add_argument("--data_dir", type=str, required=True, help="Processed LibriSpeech 10h or TIMIT dir")
    parser.add_argument("--hpeprop_dir", type=str, required=True, help="Path to Code/HP_E-prop (for src_cpc/dataset.py)")
    parser.add_argument("--save_dir", type=str, required=True, help="Output directory for checkpoints & logs")
    parser.add_argument("--feature_type", type=str, default="fbank", choices=["fbank", "mfcc"])
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--d_model", type=int, default=160)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--dim_feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_ctx_frames", type=int, default=500, help="Causal window in 100 Hz frames (default: 500 = 5.0s)")
    parser.add_argument("--cpc_horizons", type=str, default="4,8,12,16,24,32")
    parser.add_argument("--cpc_temperature", type=float, default=0.1)
    parser.add_argument("--cpc_neg_intra", type=int, default=32)
    parser.add_argument("--cpc_neg_guard", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    src_cpc = os.path.join(os.path.abspath(args.hpeprop_dir), "src_cpc")
    if src_cpc not in sys.path:
        sys.path.insert(0, src_cpc)
    from dataset import TimitDataset, timit_collate_fn  # type: ignore
    from torch.utils.data import DataLoader

    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    horizons = tuple(int(x.strip()) for x in args.cpc_horizons.split(",") if x.strip())

    train_set = TimitDataset(args.data_dir, split="train", feature_type=args.feature_type)
    dev_set = TimitDataset(args.data_dir, split="develop", feature_type=args.feature_type)

    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        collate_fn=timit_collate_fn, num_workers=2, pin_memory=(device.type == "cuda"), generator=gen,
    )
    dev_loader = DataLoader(
        dev_set, batch_size=args.batch_size, shuffle=False,
        collate_fn=timit_collate_fn, num_workers=2, pin_memory=(device.type == "cuda"),
    )

    cfg = CausalTransformerCPCConfig(
        n_in=train_set.feature_dim,
        n_layers=args.n_layers,
        d_model=args.d_model,
        nhead=args.nhead,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        max_ctx_frames=args.max_ctx_frames,
        cpc_horizons=horizons,
        cpc_temperature=args.cpc_temperature,
        cpc_neg_intra=args.cpc_neg_intra,
        cpc_neg_guard=args.cpc_neg_guard,
    )

    model = CausalTransformerCPC(cfg).to(device)
    enc_params = model.count_encoder_params()
    tot_params = model.count_total_params()
    print(
        f"Initialized CausalTransformerCPC on {device} | "
        f"layers={cfg.n_layers}, d_model={cfg.d_model}, nhead={cfg.nhead}, d_ff={cfg.dim_feedforward} | "
        f"encoder_params={enc_params:,} ({enc_params/1e6:.2f}M) | total_params={tot_params:,} ({tot_params/1e6:.2f}M)"
    )
    print(
        f"Data: {args.data_dir} | train={len(train_set)} utts ({len(train_loader)} batches), "
        f"dev={len(dev_set)} utts | horizons={cfg.cpc_horizons}, tau={cfg.cpc_temperature}, "
        f"neg_intra={cfg.cpc_neg_intra}, guard={cfg.cpc_neg_guard}, max_ctx={cfg.max_ctx_frames}f"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "data_dir": os.path.abspath(args.data_dir),
        "encoder_params": enc_params,
        "total_params": tot_params,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "config": asdict(cfg),
    }
    with open(os.path.join(args.save_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    best_dev_loss = float("inf")
    history: List[Dict] = []

    for ep in range(1, args.epochs + 1):
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"\n--- Epoch {ep:02d}/{args.epochs:02d} (lr={lr_now:.2e}) ---")
        tr = run_epoch(model, train_loader, optimizer, device, grad_clip=args.grad_clip)
        dv = run_epoch(model, dev_loader, None, device)
        scheduler.step()

        is_best = dv["loss"] < best_dev_loss
        if is_best:
            best_dev_loss = dv["loss"]
            torch.save(
                {
                    "epoch": ep,
                    "config": asdict(cfg),
                    "model_state_dict": model.state_dict(),
                    "dev_loss": dv["loss"],
                    "dev_acc": dv["acc"],
                    "encoder_params": enc_params,
                },
                os.path.join(args.save_dir, "best_model.pt"),
            )

        rec = {
            "epoch": ep,
            "lr": lr_now,
            "train_loss": tr["loss"],
            "train_acc": tr["acc"],
            "dev_loss": dv["loss"],
            "dev_acc": dv["acc"],
            "is_best": is_best,
            "elapsed_sec": tr["elapsed_sec"] + dv["elapsed_sec"],
        }
        history.append(rec)
        print(
            f"Epoch {ep:02d}/{args.epochs:02d} ({rec['elapsed_sec']:.1f}s) | "
            f"Train Loss: {tr['loss']:.4f}, Acc: {tr['acc']*100:.1f}% | "
            f"Dev Loss: {dv['loss']:.4f}, Acc: {dv['acc']*100:.1f}% {'[BEST]' if is_best else ''}"
        )

        with open(os.path.join(args.save_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

    print(f"\n[Done] Best model saved to: {os.path.join(args.save_dir, 'best_model.pt')} (best_dev_loss={best_dev_loss:.4f})")


if __name__ == "__main__":
    main()
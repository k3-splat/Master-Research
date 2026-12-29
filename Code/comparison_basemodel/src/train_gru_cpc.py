#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Latent-Space Causal GRU-CPC Baseline (van den Oord et al., 2018) trained on TIMIT
(or LibriSpeech 10h) 123-dim fbank features.

Architecture:
  - Encoder g_enc: 123 -> 512 -> 512 MLP with LayerNorm + GELU (100 Hz frame rate)
  - Autoregressive g_ar: 3-layer strictly causal (unidirectional) 512-dim GRU
    with per-layer LayerNorm, exposing layer_01, layer_02, layer_03 (each 512-dim)
    to directly match HCP 3L512's layer structure and Ridge feature dimension.
  - Objective: Multi-horizon cosine-similarity InfoNCE predicting future latent
    representations z_{t+k} (k in {4, 8, 12, 16, 24, 32} frames = 40..320 ms)
    from top-layer context c_t, using both intra-utterance (with guard band) and
    cross-utterance negatives.

Usage:
    python3 Code/comparison_basemodel/src/train_gru_cpc.py \
        --data_dir Code/HP_E-prop/data/processed/timit_v1 \
        --hpeprop_dir Code/HP_E-prop \
        --save_dir Code/comparison_basemodel/runs/gru_cpc_3L512_timit_30ep \
        --n_layers 3 --d_model 512 --epochs 30 --batch_size 32 --lr 1e-3 --device cuda
"""

from __future__ import annotations

import argparse
import json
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
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class GRUCPCConfig:
    n_in: int = 123
    d_model: int = 512
    n_layers: int = 3
    dropout: float = 0.1
    cpc_horizons: Tuple[int, ...] = (4, 8, 12, 16, 24, 32)
    cpc_temperature: float = 0.1
    cpc_neg_intra: int = 32
    cpc_neg_cross: int = 32
    cpc_neg_guard: int = 4

    @classmethod
    def from_dict(cls, d: Dict) -> "GRUCPCConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "cpc_horizons" in valid and isinstance(valid["cpc_horizons"], list):
            valid["cpc_horizons"] = tuple(int(x) for x in valid["cpc_horizons"])
        return cls(**valid)


class GRUCPCModel(nn.Module):
    def __init__(self, cfg: GRUCPCConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Sequential(
            nn.Linear(cfg.n_in, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
        )
        self.grus = nn.ModuleList([
            nn.GRU(cfg.d_model, cfg.d_model, num_layers=1, batch_first=True)
            for _ in range(cfg.n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(cfg.d_model) for _ in range(cfg.n_layers)])
        self.drop = nn.Dropout(cfg.dropout)

        # Latent-space linear predictors W_k: c_t -> predicted z_{t+k}
        self.pred_heads = nn.ModuleList([
            nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            for _ in cfg.cpc_horizons
        ])

    def count_encoder_params(self) -> int:
        mods = [self.encoder, self.grus, self.norms]
        return sum(p.numel() for m in mods for p in m.parameters())

    def count_total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            x: (B, T, n_in) float32
        Returns:
            z: (B, T, d_model) latent encoder output
            layer_outputs: list of n_layers tensors, each (B, T, d_model)
        """
        z = self.encoder(x)
        h = z
        layer_outputs: List[torch.Tensor] = []
        for k, (gru, norm) in enumerate(zip(self.grus, self.norms)):
            h, _ = gru(h)
            h = norm(h)
            layer_outputs.append(h)
            if k < self.cfg.n_layers - 1:
                h = self.drop(h)
        return z, layer_outputs

    def compute_cpc_loss(
        self,
        z: torch.Tensor,
        c_top: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, T, _ = z.shape
        device = z.device
        tau = self.cfg.cpc_temperature
        neg_intra = self.cfg.cpc_neg_intra
        neg_cross = self.cfg.cpc_neg_cross
        guard = self.cfg.cpc_neg_guard

        z_norm = F.normalize(z, dim=-1, eps=1e-8)

        # Pool of valid latent frames across the batch for cross-utterance negatives
        valid_mask = torch.arange(T, device=device).unsqueeze(0) < lengths.unsqueeze(1)
        flat_z = z_norm[valid_mask]
        n_total = int(flat_z.size(0))

        total_loss = torch.tensor(0.0, device=device)
        total_acc = 0.0
        n_terms = 0
        per_h_acc: Dict[str, float] = {}

        for h_idx, k in enumerate(self.cfg.cpc_horizons):
            preds = F.normalize(self.pred_heads[h_idx](c_top), dim=-1, eps=1e-8)
            h_loss = torch.tensor(0.0, device=device)
            h_acc = 0.0
            h_cnt = 0

            for b in range(B):
                L_b = int(lengths[b].item())
                if L_b <= k + 2 * guard + 2:
                    continue
                M = L_b - k
                t_pos = torch.arange(k, L_b, device=device)
                lo = torch.clamp(t_pos - guard, min=0)
                hi = torch.clamp(t_pos + guard + 1, max=L_b)
                excl = hi - lo
                avail = L_b - excl

                pred_b = preds[b, :M]
                tgt_b = z_norm[b, :L_b]
                pos_sim = (pred_b * tgt_b[t_pos]).sum(dim=-1, keepdim=True)  # (M, 1)

                sim_parts = [pos_sim]
                if neg_intra > 0:
                    u = torch.rand((M, neg_intra), device=device)
                    neg_idx = (u * avail.unsqueeze(1).float()).long()
                    neg_idx = torch.where(neg_idx >= lo.unsqueeze(1), neg_idx + excl.unsqueeze(1), neg_idx)
                    neg_idx = neg_idx.clamp(max=L_b - 1)
                    sim_parts.append(torch.einsum("md,mnd->mn", pred_b, tgt_b[neg_idx]))

                if neg_cross > 0 and n_total > 1:
                    cross_idx = torch.randint(0, n_total, (M, neg_cross), device=device)
                    sim_parts.append(torch.einsum("md,mnd->mn", pred_b, flat_z[cross_idx]))

                logits = torch.cat(sim_parts, dim=-1) / tau
                labels = torch.zeros(M, dtype=torch.long, device=device)
                h_loss = h_loss + F.cross_entropy(logits, labels)
                h_acc += float((logits.argmax(dim=-1) == 0).float().mean().item())
                h_cnt += 1

            if h_cnt > 0:
                total_loss = total_loss + (h_loss / h_cnt)
                acc_k = h_acc / h_cnt
                total_acc += acc_k
                n_terms += 1
                per_h_acc[f"acc_k{k}"] = acc_k

        if n_terms > 0:
            total_loss = total_loss / n_terms
            mean_acc = total_acc / n_terms
        else:
            mean_acc = 0.0

        return total_loss, {"loss": float(total_loss.item()), "acc": mean_acc, **per_h_acc}


def run_epoch(
    model: GRUCPCModel,
    loader: DataLoader,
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

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for b_idx, batch in enumerate(loader, start=1):
            feats = batch["features"].to(device, non_blocking=True)
            lengths = batch["input_lengths"].to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            z, layer_outs = model.encode(feats)
            loss, metrics = model.compute_cpc_loss(z, layer_outs[-1], lengths)

            if is_train:
                loss.backward()
                if grad_clip > 0.0:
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
        "loss": loss_sum / max(1, n_batches),
        "acc": acc_sum / max(1, n_batches),
        "elapsed_sec": time.time() - t0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Latent-Space Causal GRU-CPC on TIMIT / LibriSpeech.")
    parser.add_argument("--data_dir", type=str, required=True, help="Processed TIMIT or LibriSpeech directory")
    parser.add_argument("--hpeprop_dir", type=str, required=True, help="Path to Code/HP_E-prop")
    parser.add_argument("--save_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--feature_type", type=str, default="fbank", choices=["fbank", "mfcc"])
    parser.add_argument("--n_layers", type=int, default=3)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--cpc_horizons", type=str, default="4,8,12,16,24,32")
    parser.add_argument("--cpc_temperature", type=float, default=0.1)
    parser.add_argument("--cpc_neg_intra", type=int, default=32)
    parser.add_argument("--cpc_neg_cross", type=int, default=32)
    parser.add_argument("--cpc_neg_guard", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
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

    cfg = GRUCPCConfig(
        n_in=train_set.feature_dim,
        d_model=args.d_model,
        n_layers=args.n_layers,
        dropout=args.dropout,
        cpc_horizons=horizons,
        cpc_temperature=args.cpc_temperature,
        cpc_neg_intra=args.cpc_neg_intra,
        cpc_neg_cross=args.cpc_neg_cross,
        cpc_neg_guard=args.cpc_neg_guard,
    )
    model = GRUCPCModel(cfg).to(device)
    enc_params = model.count_encoder_params()
    tot_params = model.count_total_params()

    print(
        f"Initialized GRUCPCModel on {device} | layers={cfg.n_layers}, d_model={cfg.d_model} | "
        f"encoder_params={enc_params:,} ({enc_params/1e6:.2f}M), total_params={tot_params:,} ({tot_params/1e6:.2f}M)"
    )
    print(
        f"Data: {args.data_dir} | train={len(train_set)} utts ({len(train_loader)} batches), dev={len(dev_set)} utts | "
        f"horizons={cfg.cpc_horizons}, tau={cfg.cpc_temperature}, neg_intra={cfg.cpc_neg_intra}, "
        f"neg_cross={cfg.cpc_neg_cross}, guard={cfg.cpc_neg_guard}"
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
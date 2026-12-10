#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage-2 CTC Readout Training & 39-Phoneme PER Evaluation Script for Predictive E-prop.

Uses the exact same CTC readout architecture, optimizer, 61-phoneme training, and
39-phoneme Core Test PER protocol as HP E-prop's `eval_ctc.py`.

Supported representations (`--rep_type`):
  - `z_bar_bar`   : Double-exponential filtered spike trace (N_rec)
  - `spikes`      : Raw binary spikes (N_rec)
  - `a`           : Long-timescale ALIF adaptation trace (tau_alif, N_rec)
  - `z_bar_bar_a` : Concatenation of [z_bar_bar, a] (2 * N_rec)

Note on caching and `--ema_decay`:
  Feature caches always store raw (pre-EMA) extracted representations.
  When `--ema_decay > 0` is specified, temporal EMA smoothing is applied
  after loading or extracting the representations, allowing instant reuse
  of existing caches across different EMA decay values.

Note on `--zero_w_out`:
  When `--zero_w_out` is enabled, `model.w_out` is zeroed out before feature
  extraction so that `y^t = 0` and the input error becomes `d^t = -x^t`.
  Use a separate `--cache_path` (e.g., `cache_best_zbarbar_last_zeroWout.pt`)
  so it does not collide with standard caches.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from itertools import groupby
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dataset import build_timit_dataloaders, load_phoneme_mappings
from predictive_eprop_model import PredictiveEPropConfig, PredictiveEPropNetwork


def levenshtein_distance(ref: Sequence[int], hyp: Sequence[int]) -> int:
    n = len(ref)
    m = len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    curr = [0] * (m + 1)

    for i in range(1, n + 1):
        curr[0] = i
        r_i = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_i == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev

    return prev[m]


def ctc_greedy_decode(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor,
    blank_id: int,
) -> List[List[int]]:
    preds = log_probs.argmax(dim=-1).transpose(0, 1).cpu().tolist()
    lengths = input_lengths.cpu().tolist()
    decoded: List[List[int]] = []

    for seq, length in zip(preds, lengths):
        valid_seq = seq[: int(length)]
        collapsed = [k for k, _ in groupby(valid_seq) if k != blank_id]
        decoded.append(collapsed)

    return decoded


def compute_per_39(
    hyp_61_list: List[List[int]],
    ref_61_list: List[List[int]],
    phn61_to_39: np.ndarray,
) -> Tuple[float, int, int]:
    total_edits = 0
    total_ref = 0

    for hyp_61, ref_61 in zip(hyp_61_list, ref_61_list):
        hyp_39 = [int(phn61_to_39[p]) for p in hyp_61]
        ref_39 = [int(phn61_to_39[p]) for p in ref_61]
        total_edits += levenshtein_distance(ref_39, hyp_39)
        total_ref += len(ref_39)

    per = 100.0 * total_edits / max(1, total_ref)
    return per, total_edits, total_ref


class CachedFeatureDataset(Dataset):
    def __init__(self, features: List[torch.Tensor], targets: List[torch.Tensor]) -> None:
        assert len(features) == len(targets)
        self.features = features
        self.targets = targets

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.targets[idx]


def cached_collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    feats, tgts = zip(*batch)
    input_lengths = torch.tensor([f.size(0) for f in feats], dtype=torch.long)
    target_lengths = torch.tensor([t.size(0) for t in tgts], dtype=torch.long)
    padded_feats = nn.utils.rnn.pad_sequence(
        [f.to(torch.float32) for f in feats], batch_first=True, padding_value=0.0
    )
    concat_targets = torch.cat(tgts, dim=0)
    return {
        "features": padded_feats,
        "input_lengths": input_lengths,
        "ctc_targets": concat_targets,
        "target_lengths": target_lengths,
    }


def apply_temporal_ema(x: torch.Tensor, decay: float) -> torch.Tensor:
    if decay <= 0.0:
        return x
    out = torch.empty_like(x)
    state = torch.zeros_like(x[:, 0, :])
    alpha = 1.0 - decay
    for t in range(x.size(1)):
        state = decay * state + alpha * x[:, t, :]
        out[:, t, :] = state
    return out


def apply_ema_to_feature_list(
    feats: List[torch.Tensor],
    decay: float,
    cache_dtype: torch.dtype,
) -> List[torch.Tensor]:
    if decay <= 0.0:
        return feats
    smoothed: List[torch.Tensor] = []
    for f in feats:
        f_32 = f.to(torch.float32).unsqueeze(0)  # (1, T, D)
        f_ema = apply_temporal_ema(f_32, decay=decay).squeeze(0)
        smoothed.append(f_ema.to(cache_dtype))
    return smoothed


@torch.no_grad()
def extract_split_representations(
    loader: DataLoader,
    model: PredictiveEPropNetwork,
    device: torch.device,
    rep_type: str = "z_bar_bar",
    frame_pool: str = "last",
    cache_fp16: bool = True,
    split_name: str = "train",
) -> Tuple[List[torch.Tensor], List[torch.Tensor], Dict[str, float]]:
    if rep_type not in ("z_bar_bar", "spikes", "a", "z_bar_bar_a"):
        raise ValueError(
            f"Unsupported rep_type: '{rep_type}'. Choose 'z_bar_bar', 'spikes', 'a', or 'z_bar_bar_a'."
        )
    if frame_pool not in ("last", "mean"):
        raise ValueError(f"Unsupported frame_pool: '{frame_pool}'. Choose 'last' or 'mean'.")

    feats_out: List[torch.Tensor] = []
    targets_out: List[torch.Tensor] = []

    repeat_steps = model.cfg.frame_repeat_steps
    cache_dtype = torch.float16 if cache_fp16 else torch.float32
    want_z_bar_bar = rep_type in ("z_bar_bar", "z_bar_bar_a")
    want_spikes = rep_type == "spikes"
    want_a = rep_type in ("a", "z_bar_bar_a")

    sum_e0 = 0.0
    sum_fr = 0.0
    num_batches = len(loader)
    t0 = time.time()

    for b_idx, batch in enumerate(loader, start=1):
        raw_feats = batch["features"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        input_lengths = batch["input_lengths"]
        ctc_targets = batch["ctc_targets"]
        target_lengths = batch["target_lengths"]

        bsz, t_max, _ = raw_feats.shape

        out = model.forward_batch(
            raw_feats,
            mask=mask,
            train=False,
            xi=1.0,
            return_spikes=want_spikes,
            return_z_bar_bar=want_z_bar_bar,
            return_a=want_a,
        )
        sum_e0 += out["loss_e0"].item()
        sum_fr += out["fr_hz"].item()

        if rep_type == "z_bar_bar":
            seq_rep = out["z_bar_bar"]
        elif rep_type == "spikes":
            seq_rep = out["spikes"]
        elif rep_type == "a":
            seq_rep = out["a"]
        else:  # "z_bar_bar_a"
            seq_rep = torch.cat([out["z_bar_bar"], out["a"]], dim=-1)

        seq_reshaped = seq_rep.view(bsz, t_max, repeat_steps, -1)
        if frame_pool == "last":
            rep = seq_reshaped[:, :, -1, :]
        else:
            rep = seq_reshaped.mean(dim=2)

        offset = 0
        for b in range(bsz):
            t_len = int(input_lengths[b].item())
            l_len = int(target_lengths[b].item())
            feats_out.append(rep[b, :t_len, :].detach().cpu().to(cache_dtype))
            targets_out.append(ctc_targets[offset : offset + l_len].detach().cpu().clone())
            offset += l_len

        if b_idx % 50 == 0 or b_idx == num_batches:
            elapsed = time.time() - t0
            print(f"  [Extract {split_name:7s}] {b_idx:04d}/{num_batches:04d} batches ({elapsed:.1f}s)")

    stats: Dict[str, float] = {
        "num_utterances": float(len(feats_out)),
        "feature_dim": float(feats_out[0].size(1)) if feats_out else 0.0,
        "extract_sec": time.time() - t0,
        "e0": sum_e0 / max(1, num_batches),
        "fr_hz": sum_fr / max(1, num_batches),
        "tau_r": float(model.cfg.tau_r),
        "tau_d": float(model.cfg.tau_d),
        "tau_alif": float(model.cfg.tau_alif),
    }
    return feats_out, targets_out, stats


class CTCReadout(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        readout_type: str = "linear",
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if readout_type == "linear":
            self.net = nn.Sequential(
                nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
                nn.Linear(in_dim, out_dim),
            )
        elif readout_type == "mlp":
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
                nn.Linear(hidden_dim, out_dim),
            )
        else:
            raise ValueError(f"Unsupported readout_type: '{readout_type}'. Choose 'linear' or 'mlp'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def evaluate_readout(
    readout: nn.Module,
    loader: DataLoader,
    ctc_loss_fn: nn.CTCLoss,
    blank_id: int,
    phn61_to_39: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    readout.eval()
    total_loss = 0.0
    num_batches = 0
    all_hyps: List[List[int]] = []
    all_refs: List[List[int]] = []

    for batch in loader:
        feats = batch["features"].to(device, non_blocking=True)
        input_lengths = batch["input_lengths"].to(device, non_blocking=True)
        ctc_targets = batch["ctc_targets"].to(device, non_blocking=True)
        target_lengths = batch["target_lengths"].to(device, non_blocking=True)

        logits = readout(feats)
        log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)
        loss = ctc_loss_fn(log_probs, ctc_targets, input_lengths, target_lengths)

        total_loss += loss.item()
        num_batches += 1

        hyps = ctc_greedy_decode(log_probs, input_lengths, blank_id=blank_id)
        all_hyps.extend(hyps)

        tgts_cpu = batch["ctc_targets"].tolist()
        tlen_cpu = batch["target_lengths"].tolist()
        offset = 0
        for l_len in tlen_cpu:
            all_refs.append(tgts_cpu[offset : offset + l_len])
            offset += l_len

    per_39, total_edits, total_ref = compute_per_39(all_hyps, all_refs, phn61_to_39)
    return {
        "ctc_loss": total_loss / max(1, num_batches),
        "per_39": per_39,
        "total_edits": float(total_edits),
        "total_ref_phonemes": float(total_ref),
    }


def save_ctc_curves(history: Dict[str, List[float]], title: str, out_path: str) -> None:
    epochs = history["epoch"]
    if not epochs:
        return

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    axes[0].plot(epochs, history["train_ctc_loss"], marker="o", markersize=3, label="Train CTC Loss")
    axes[0].plot(epochs, history["dev_ctc_loss"], marker="s", markersize=3, linestyle="--", label="Dev CTC Loss")
    axes[0].set_ylabel("CTC Loss")
    axes[0].set_title(title)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["dev_per_39"], marker="s", markersize=3, color="tab:red", label="Dev PER (39 phn) [%]")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("PER [%]")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    default_cfg = PredictiveEPropConfig()
    parser = argparse.ArgumentParser(description="Stage-2 CTC evaluation for Predictive E-prop.")

    parser.add_argument("--checkpoint", type=str, default="", help="Path to Stage-1 checkpoint (.pt)")
    parser.add_argument("--timit_dir", type=str, default="")
    parser.add_argument("--feature_type", type=str, default="fbank", choices=["mfcc", "fbank"])
    parser.add_argument("--untrained", action="store_true", help="Evaluate randomly initialized Predictive E-prop")
    parser.add_argument(
        "--zero_w_out",
        action="store_true",
        help="Zero out W_out (y^t = 0) during feature extraction to isolate W_rec quality",
    )
    parser.add_argument("--n_rec", type=int, default=1024, help="Used only when --untrained without --checkpoint")
    parser.add_argument("--input_scale", type=float, default=0.1, help="Used only when --untrained without --checkpoint")

    parser.add_argument(
        "--rep_type",
        type=str,
        default="z_bar_bar",
        choices=["z_bar_bar", "spikes", "a", "z_bar_bar_a"],
    )
    parser.add_argument("--frame_pool", type=str, default="last", choices=["last", "mean"])
    parser.add_argument("--extract_batch_size", type=int, default=16)
    parser.add_argument("--ema_decay", type=float, default=0.0)
    parser.add_argument("--standardize_rep", action="store_true")
    parser.add_argument("--cache_path", type=str, default="")
    parser.add_argument("--no_fp16_cache", action="store_true")

    parser.add_argument("--readout_type", type=str, default="mlp", choices=["linear", "mlp"])
    parser.add_argument("--readout_hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--lr_factor", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument("--device", type=str, default=default_cfg.device)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    ckpt_epoch: Optional[int] = None

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        pe_cfg = PredictiveEPropConfig.from_dict(ckpt["config"], device=str(device))
        ckpt_epoch = int(ckpt.get("epoch", -1))
        # 評価時は決定論的に抽出するため OU ノイズを無効化
        pe_cfg.ou_sigma = 0.0
        model = PredictiveEPropNetwork(pe_cfg).to(device)
        if not args.untrained:
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"[Loaded checkpoint] {args.checkpoint} (epoch={ckpt_epoch})")
        else:
            print(f"[Untrained mode] Initialized random Predictive E-prop with config from {args.checkpoint}")
    elif args.untrained:
        pe_cfg = PredictiveEPropConfig(
            processed_timit_dir=args.timit_dir or PredictiveEPropConfig().processed_timit_dir,
            feature_type=args.feature_type,
            input_scale=args.input_scale,
            n_rec=args.n_rec,
            ou_sigma=0.0,
            seed=args.seed,
            device=str(device),
        )
        model = PredictiveEPropNetwork(pe_cfg).to(device)
        print(f"[Untrained mode] Initialized random Predictive E-prop (n_rec={pe_cfg.n_rec})")
    else:
        raise ValueError("Specify --checkpoint, or use --untrained.")

    if args.zero_w_out:
        with torch.no_grad():
            model.w_out.zero_()
        print("[Ablation] Zeroed out model.w_out (y^t = 0) for W_rec-only evaluation.")

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    timit_dir = args.timit_dir or pe_cfg.processed_timit_dir
    feature_type = pe_cfg.feature_type

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"pe_{args.rep_type}-{args.frame_pool}_{args.readout_type}"
    if args.ema_decay > 0.0:
        tag = f"{tag}_ema{args.ema_decay:g}"
    if args.zero_w_out:
        tag = f"{tag}_zeroWout"
    if args.untrained:
        tag = f"untrained_{tag}"
    if args.out_dir:
        out_dir = args.out_dir
    elif args.checkpoint:
        ckpt_dir = os.path.dirname(os.path.abspath(args.checkpoint))
        out_dir = os.path.join(ckpt_dir, "ctc_eval", f"{tag}_{run_ts}")
    else:
        out_dir = os.path.join("./runs/ctc_eval_pe", f"{tag}_{run_ts}")
    os.makedirs(out_dir, exist_ok=True)

    mappings = load_phoneme_mappings(timit_dir)
    num_classes_61 = mappings["num_classes_61"]
    blank_id = mappings["blank_id_61"]
    phn61_to_39 = mappings["phn61_to_39"]
    out_dim = num_classes_61 + 1

    cache_dtype = torch.float32 if args.no_fp16_cache else torch.float16

    if args.cache_path and os.path.isfile(args.cache_path):
        print(f"[Loading cached representations] {args.cache_path}")
        cached = torch.load(args.cache_path, map_location="cpu", weights_only=False)
        tr_feats, tr_tgts, tr_stats = cached["train"]
        dv_feats, dv_tgts, dv_stats = cached["develop"]
        te_feats, te_tgts, te_stats = cached["test"]
    else:
        print(
            f"\n=== Extracting Predictive E-prop representations "
            f"(rep_type={args.rep_type}, frame_pool={args.frame_pool}, n_rec={pe_cfg.n_rec}, zero_w_out={args.zero_w_out}) ==="
        )
        raw_train_loader, raw_dev_loader, raw_test_loader = build_timit_dataloaders(
            processed_dir=timit_dir,
            feature_type=feature_type,
            batch_size=args.extract_batch_size,
            eval_batch_size=args.extract_batch_size,
            pin_memory=(device.type == "cuda"),
        )
        raw_train_eval_loader = DataLoader(
            raw_train_loader.dataset,
            batch_size=args.extract_batch_size,
            shuffle=False,
            collate_fn=raw_train_loader.collate_fn,
            pin_memory=(device.type == "cuda"),
        )

        tr_feats, tr_tgts, tr_stats = extract_split_representations(
            raw_train_eval_loader,
            model,
            device,
            rep_type=args.rep_type,
            frame_pool=args.frame_pool,
            cache_fp16=(not args.no_fp16_cache),
            split_name="train",
        )
        dv_feats, dv_tgts, dv_stats = extract_split_representations(
            raw_dev_loader,
            model,
            device,
            rep_type=args.rep_type,
            frame_pool=args.frame_pool,
            cache_fp16=(not args.no_fp16_cache),
            split_name="develop",
        )
        te_feats, te_tgts, te_stats = extract_split_representations(
            raw_test_loader,
            model,
            device,
            rep_type=args.rep_type,
            frame_pool=args.frame_pool,
            cache_fp16=(not args.no_fp16_cache),
            split_name="test",
        )

        if args.cache_path:
            os.makedirs(os.path.dirname(os.path.abspath(args.cache_path)), exist_ok=True)
            torch.save(
                {
                    "train": (tr_feats, tr_tgts, tr_stats),
                    "develop": (dv_feats, dv_tgts, dv_stats),
                    "test": (te_feats, te_tgts, te_stats),
                },
                args.cache_path,
            )
            print(f"[Saved feature cache] {args.cache_path}")

    if args.ema_decay > 0.0:
        print(f"[Applying temporal EMA smoothing to representations (ema_decay={args.ema_decay:g})]")
        tr_feats = apply_ema_to_feature_list(tr_feats, args.ema_decay, cache_dtype)
        dv_feats = apply_ema_to_feature_list(dv_feats, args.ema_decay, cache_dtype)
        te_feats = apply_ema_to_feature_list(te_feats, args.ema_decay, cache_dtype)

    if args.standardize_rep:
        print("[Standardizing extracted representations using train statistics]")
        cat_tr = torch.cat([f.to(torch.float32) for f in tr_feats], dim=0)
        rep_mean = cat_tr.mean(dim=0, keepdim=True)
        rep_std = cat_tr.std(dim=0, keepdim=True).clamp(min=1e-6)
        tr_feats = [((f.to(torch.float32) - rep_mean) / rep_std).to(cache_dtype) for f in tr_feats]
        dv_feats = [((f.to(torch.float32) - rep_mean) / rep_std).to(cache_dtype) for f in dv_feats]
        te_feats = [((f.to(torch.float32) - rep_mean) / rep_std).to(cache_dtype) for f in te_feats]

    rep_dim = int(tr_feats[0].size(1))
    print(f"Representation dim: {rep_dim} | Output classes: {out_dim} (61 phonemes + blank={blank_id})")

    g = torch.Generator()
    g.manual_seed(args.seed)

    tr_loader = DataLoader(
        CachedFeatureDataset(tr_feats, tr_tgts),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=cached_collate_fn,
        generator=g,
    )
    dv_loader = DataLoader(
        CachedFeatureDataset(dv_feats, dv_tgts),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=cached_collate_fn,
    )
    te_loader = DataLoader(
        CachedFeatureDataset(te_feats, te_tgts),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=cached_collate_fn,
    )

    readout = CTCReadout(
        in_dim=rep_dim,
        out_dim=out_dim,
        readout_type=args.readout_type,
        hidden_dim=args.readout_hidden,
        dropout=args.dropout,
    ).to(device)

    ctc_loss_fn = nn.CTCLoss(blank=blank_id, zero_infinity=True)
    optimizer = torch.optim.AdamW(readout.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=args.lr_factor, patience=args.lr_patience
        )
        if args.lr_patience > 0
        else None
    )

    history: Dict[str, List[float]] = {
        "epoch": [],
        "lr": [],
        "train_ctc_loss": [],
        "dev_ctc_loss": [],
        "dev_per_39": [],
    }

    best_dev_per = float("inf")
    best_epoch = -1
    best_readout_path = os.path.join(out_dir, "best_readout.pt")

    print(f"\n=== Training CTC Readout ({args.readout_type}, dim={rep_dim}->{out_dim}) ===")
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        readout.train()
        tr_loss_sum = 0.0
        n_tr_batches = 0

        for batch in tr_loader:
            feats = batch["features"].to(device, non_blocking=True)
            input_lengths = batch["input_lengths"].to(device, non_blocking=True)
            ctc_targets = batch["ctc_targets"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = readout(feats)
            log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)
            loss = ctc_loss_fn(log_probs, ctc_targets, input_lengths, target_lengths)
            loss.backward()

            if args.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(readout.parameters(), args.grad_clip)
            optimizer.step()

            tr_loss_sum += loss.item()
            n_tr_batches += 1

        tr_loss = tr_loss_sum / max(1, n_tr_batches)
        dev_metrics = evaluate_readout(readout, dv_loader, ctc_loss_fn, blank_id, phn61_to_39, device)
        curr_lr = optimizer.param_groups[0]["lr"]

        if scheduler is not None:
            scheduler.step(dev_metrics["per_39"])

        history["epoch"].append(float(epoch))
        history["lr"].append(float(curr_lr))
        history["train_ctc_loss"].append(tr_loss)
        history["dev_ctc_loss"].append(dev_metrics["ctc_loss"])
        history["dev_per_39"].append(dev_metrics["per_39"])

        is_best = dev_metrics["per_39"] < best_dev_per
        if is_best:
            best_dev_per = dev_metrics["per_39"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "dev_per_39": best_dev_per,
                    "readout_state_dict": readout.state_dict(),
                    "in_dim": rep_dim,
                    "out_dim": out_dim,
                    "readout_type": args.readout_type,
                    "readout_hidden": args.readout_hidden,
                    "dropout": args.dropout,
                },
                best_readout_path,
            )

        ep_sec = time.time() - t_ep
        mark = " [BEST]" if is_best else ""
        print(
            f"  Epoch {epoch:03d}/{args.epochs:03d} ({ep_sec:.1f}s, lr={curr_lr:.2e}) | "
            f"Train Loss: {tr_loss:.4f} | Dev Loss: {dev_metrics['ctc_loss']:.4f} | "
            f"Dev PER(39): {dev_metrics['per_39']:.2f}%{mark}"
        )

    best_ckpt = torch.load(best_readout_path, map_location=device, weights_only=False)
    readout.load_state_dict(best_ckpt["readout_state_dict"])

    final_dev = evaluate_readout(readout, dv_loader, ctc_loss_fn, blank_id, phn61_to_39, device)
    final_test = evaluate_readout(readout, te_loader, ctc_loss_fn, blank_id, phn61_to_39, device)

    print("\n=== Final Evaluation (Best Dev Checkpoint) ===")
    print(f"  Best Epoch        : {best_epoch}")
    print(f"  Develop PER (39)  : {final_dev['per_39']:.2f}% (CTC Loss: {final_dev['ctc_loss']:.4f})")
    print(f"  Core Test PER (39): {final_test['per_39']:.2f}% (CTC Loss: {final_test['ctc_loss']:.4f})")

    results_payload: Dict[str, Any] = {
        "model_type": "predictive_eprop",
        "timestamp": run_ts,
        "command": " ".join(sys.argv),
        "checkpoint": os.path.abspath(args.checkpoint) if args.checkpoint else "",
        "checkpoint_epoch": ckpt_epoch,
        "untrained": args.untrained,
        "zero_w_out": args.zero_w_out,
        "timit_dir": os.path.abspath(timit_dir),
        "feature_type": feature_type,
        "rep_type": args.rep_type,
        "frame_pool": args.frame_pool,
        "representation_dim": rep_dim,
        "ema_decay": args.ema_decay,
        "standardize_rep": args.standardize_rep,
        "readout_type": args.readout_type,
        "readout_hidden": args.readout_hidden,
        "dropout": args.dropout,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "extract_stats": {
            "train": tr_stats,
            "develop": dv_stats,
            "test": te_stats,
        },
        "best_epoch": best_epoch,
        "develop": final_dev,
        "test": final_test,
        "history": history,
    }

    with open(os.path.join(out_dir, "eval_results.json"), "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2, ensure_ascii=False)

    save_ctc_curves(
        history,
        title=f"Predictive E-prop CTC ({tag}) | Test PER(39): {final_test['per_39']:.2f}%",
        out_path=os.path.join(out_dir, "ctc_curves.png"),
    )
    print(f"[Saved evaluation results] {out_dir}")


if __name__ == "__main__":
    main()
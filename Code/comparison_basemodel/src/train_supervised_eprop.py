#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task-Difficulty Isolation Baseline: Supervised Framewise Phoneme E-prop
(Bellec et al., 2020, Nature Communications) implemented in PyTorch on top of
the exact same `HPEPropNetwork` (ALIF/LIF + EligibilityTrace2D) as HCP E-prop.

Key properties:
  - Identical SNN architecture, neuron dynamics (tau_mem, tau_alif, alif_ratios,
    rec_sparsity=0.9, refractory_ms=5.0, frame_repeat_ms=5.0), and local e-prop
    eligibility traces as HCP E-prop.
  - Strictly causal (unidirectional) & strictly local learning (NO BPTT,
    NO inter-layer backpropagation): each layer has a local linear readout head
    predicting 61 TIMIT phonemes per frame, sending broadcast alignment learning
    signals L_k = B_k @ (p_k - y) locally into W_rec[k] and W_bottom[k].
  - Supports `--resume` to continue training from a saved checkpoint.
  - Saves `best_model.pt` in exact `HPEPropNetwork` checkpoint format so that
    `Code/comparison_basemodel/src/extract_hcp_podcast.py` and
    `Code/HP_E-prop/src_cpc/eval_ctc_z_bar_bar.py` work directly without modification.

Usage:
    python3 Code/comparison_basemodel/src/train_supervised_eprop.py \
        --timit_dir Code/HP_E-prop/data/processed/timit_v1 \
        --hpeprop_dir Code/HP_E-prop \
        --save_dir Code/comparison_basemodel/runs/sup_eprop_3L512_timit_20ep \
        --n_layers 3 --n_hidden 512 --epochs 10 --batch_size 16 --lr 0.001 --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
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


class SupervisedEPropReadouts(nn.Module):
    """Per-layer linear phoneme readout heads and broadcast matrices for local e-prop."""

    def __init__(
        self,
        layer_sizes: Tuple[int, ...],
        n_classes: int,
        eprop_mode: str = "symmetric",
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.n_layers = len(layer_sizes)
        self.n_classes = n_classes
        self.eprop_mode = eprop_mode

        self.w_cls = nn.ParameterList()
        self.b_cls = nn.ParameterList()
        for k, n_curr in enumerate(layer_sizes):
            self.w_cls.append(
                nn.Parameter(
                    torch.randn(n_classes, n_curr, device=device, dtype=dtype) / math.sqrt(n_curr)
                )
            )
            self.b_cls.append(nn.Parameter(torch.zeros(n_classes, device=device, dtype=dtype)))
            self.register_buffer(
                f"B_cls_{k}",
                torch.randn(n_classes, n_curr, device=device, dtype=dtype) / math.sqrt(n_classes),
            )

    def get_broadcast_matrix(self, k: int) -> torch.Tensor:
        """Returns (n_classes, n_curr) matrix used to map error (B, n_classes) -> L (B, n_curr)."""
        if self.eprop_mode == "symmetric":
            return self.w_cls[k].detach()
        return getattr(self, f"B_cls_{k}")


@torch.no_grad()
def forward_batch_supervised_eprop(
    net,
    readouts: SupervisedEPropReadouts,
    optimizer: Optional[torch.optim.Optimizer],
    features: torch.Tensor,
    mask: torch.Tensor,
    labels_61: torch.Tensor,
    phn61_to_39: torch.Tensor,
    train: bool = True,
    readout_mode: str = "all",
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """
    1 バッチ分のフレーム単位教師あり E-prop 順伝播・オンライン更新を実行する。
    順伝播ダイナミクスは `HPEPropNetwork._forward_batch_cpc` と完全一致。
    """
    cfg = net.cfg
    dev = cfg.device
    dt = cfg.dtype
    L = net.n_layers
    batch_size, n_frames, _ = features.shape
    repeat_steps = cfg.frame_repeat_steps
    seq_len = n_frames * repeat_steps
    train_w_bottom = not cfg.freeze_w_bottom
    update_steps = cfg.update_interval_steps

    supervised_layers = list(range(L)) if readout_mode == "all" else [L - 1]

    net.reset_state(batch_size, allocate_traces=train)

    x_seq = features.to(device=dev, dtype=dt).repeat_interleave(repeat_steps, dim=1)
    m_seq = mask.to(device=dev, dtype=dt).repeat_interleave(repeat_steps, dim=1)
    mask_f = mask.to(device=dev, dtype=dt)                  # (B, n_frames)
    labels_61 = labels_61.to(device=dev, dtype=torch.long)  # (B, n_frames)
    labels_39 = phn61_to_39[labels_61]                      # (B, n_frames)

    valid_steps_per_sample = m_seq.sum(dim=1, keepdim=True).clamp(min=1.0)
    spike_counts = [torch.zeros(batch_size, net.layer_sizes[k], device=dev, dtype=dt) for k in range(L)]
    win_spikes = [torch.zeros(batch_size, net.layer_sizes[k], device=dev, dtype=dt) for k in range(L)]
    win_valid_steps = torch.zeros(batch_size, 1, device=dev, dtype=dt)

    # 学習対象のパラメータと勾配蓄積バッファ
    grad_acc: Dict[str, torch.Tensor] = {}
    trainable_params: List[Tuple[str, nn.Parameter]] = []
    if train:
        for k in range(L):
            trainable_params.append((f"w_rec.{k}", net.w_rec[k]))
            grad_acc[f"w_rec.{k}"] = torch.zeros_like(net.w_rec[k])
            if train_w_bottom:
                trainable_params.append((f"w_bottom.{k}", net.w_bottom[k]))
                grad_acc[f"w_bottom.{k}"] = torch.zeros_like(net.w_bottom[k])
            if k in supervised_layers:
                trainable_params.append((f"w_cls.{k}", readouts.w_cls[k]))
                trainable_params.append((f"b_cls.{k}", readouts.b_cls[k]))
                grad_acc[f"w_cls.{k}"] = torch.zeros_like(readouts.w_cls[k])
                grad_acc[f"b_cls.{k}"] = torch.zeros_like(readouts.b_cls[k])

    w_rec_eff = [net.w_rec[k] * net.get_rec_mask(k) for k in range(L)]
    f_target = cfg.f_target_per_step

    ce_loss_sum = [0.0 for _ in range(L)]
    correct_61 = [0.0 for _ in range(L)]
    correct_39 = [0.0 for _ in range(L)]
    total_valid_frames = 0.0
    total_loss_reg = 0.0
    reg_window_count = 0

    ones_b1 = torch.ones((batch_size, 1), device=dev, dtype=dt)

    for t in range(seq_len):
        x_t = x_seq[:, t, :]
        m_t = m_seq[:, t : t + 1]  # (B, 1)

        # 1. 全層の発火・疑似微分・二重指数フィルタ済みスパイク計算
        z_bar_bar_curr: List[torch.Tensor] = []
        for k in range(L):
            z_k, z_bar_bar_k = net.layers[k].compute_spike_and_surrogate()
            z_bar_bar_curr.append(z_bar_bar_k)
            spike_counts[k].add_(z_k * m_t)
            win_spikes[k].add_(z_k * m_t)
        win_valid_steps.add_(m_t)

        # 2. 適格性トレースの 1 ms ステップ更新
        if train:
            for k in range(L):
                layer_k = net.layers[k]
                net.et_rec[k].update(
                    layer_k.alpha, layer_k.rho, layer_k.beta,
                    layer_k.psi_prev, layer_k.psi, layer_k.b_prev, layer_k.z_prev,
                    layer_k.z_bar_bar_prev, mask_t=m_t,
                )
                if train_w_bottom:
                    et_bot_k = net.et_bottom[k]
                    assert et_bot_k is not None
                    et_bot_k.update(
                        layer_k.alpha, layer_k.rho, layer_k.beta,
                        layer_k.psi_prev, layer_k.psi, layer_k.b_prev, layer_k.z_prev,
                        net.e_prev[k], mask_t=m_t,
                    )

        # 3. フレーム境界でフレーム単位音素分類 CE 損失 & 局所 E-prop 勾配を蓄積
        if (t + 1) % repeat_steps == 0:
            f_idx = t // repeat_steps
            m_f = mask_f[:, f_idx]  # (B,)
            valid_f = m_f > 0.5
            n_val_f = float(m_f.sum().item())
            if n_val_f > 0.0:
                total_valid_frames += n_val_f
                y61_f = labels_61[:, f_idx]  # (B,)
                y39_f = labels_39[:, f_idx]  # (B,)

                for k in supervised_layers:
                    z_bb_k = z_bar_bar_curr[k]  # (B, n_curr)
                    logits_k = torch.matmul(z_bb_k, readouts.w_cls[k].t()) + readouts.b_cls[k]
                    ce_vec = F.cross_entropy(logits_k, y61_f, reduction="none") * m_f
                    ce_loss_sum[k] += float(ce_vec.sum().item())

                    pred61 = logits_k.argmax(dim=-1)
                    pred39 = phn61_to_39[pred61]
                    correct_61[k] += float(((pred61 == y61_f) & valid_f).sum().item())
                    correct_39[k] += float(((pred39 == y39_f) & valid_f).sum().item())

                    if train:
                        probs_k = F.softmax(logits_k, dim=-1)
                        d_k = probs_k.clone()
                        d_k.scatter_add_(1, y61_f.unsqueeze(1), -ones_b1)
                        d_k.mul_(m_f.unsqueeze(1))  # (B, n_classes)

                        B_mat = readouts.get_broadcast_matrix(k)  # (n_classes, n_curr)
                        L_k = torch.matmul(d_k, B_mat)            # (B, n_curr)

                        grad_acc[f"w_rec.{k}"].add_(
                            torch.einsum("bi,bij->ij", L_k, net.et_rec[k].e_bar_bar)
                        )
                        if train_w_bottom:
                            et_bot_k = net.et_bottom[k]
                            assert et_bot_k is not None
                            grad_acc[f"w_bottom.{k}"].add_(
                                torch.einsum("bi,bij->ij", L_k, et_bot_k.e_bar_bar)
                            )
                        grad_acc[f"w_cls.{k}"].add_(torch.matmul(d_k.t(), z_bb_k))
                        grad_acc[f"b_cls.{k}"].add_(d_k.sum(dim=0))

        # 4. 膜電位・適応変数の更新（純粋ボトムアップ + 層内再帰、HCP E-prop と完全同一）
        u_drive: List[torch.Tensor] = []
        for k in range(L):
            u_k = (x_t * cfg.input_scale) if k == 0 else z_bar_bar_curr[k - 1]
            u_drive.append(u_k)
            I_rec_k = torch.matmul(z_bar_bar_curr[k], w_rec_eff[k].t())
            I_bottom_k = torch.matmul(u_k, net.w_bottom[k].t())
            net.layers[k].update_membrane_and_adaptation(
                e_self=None, I_bottom=I_bottom_k, I_rec=I_rec_k
            )
        net.e_prev = u_drive

        # 5. 指定間隔（100 ms）ごとに発火率正則化 & パラメータ更新
        is_update_step = (
            (update_steps is not None and (t + 1) % update_steps == 0)
            or (t == seq_len - 1)
        )
        if is_update_step:
            win_active = (win_valid_steps > 0).to(dt)
            num_active = float(win_active.sum().item())

            if num_active > 0.0:
                win_denom = win_valid_steps.clamp(min=1.0)
                f_av_win = [win_spikes[k] / win_denom for k in range(L)]

                loss_reg_win = 0.0
                for k in range(L):
                    reg_k = 0.5 * (f_av_win[k] - f_target).pow(2).sum(dim=-1, keepdim=True)
                    loss_reg_win += float((reg_k * win_active).sum().item()) / num_active
                total_loss_reg += loss_reg_win
                reg_window_count += 1

                if train and optimizer is not None:
                    if cfg.c_reg > 0.0:
                        L_reg = [
                            (cfg.c_reg * (f_av_win[k] - f_target) / win_denom) * win_active
                            for k in range(L)
                        ]
                        for k in range(L):
                            grad_acc[f"w_rec.{k}"].add_(
                                torch.einsum("bi,bij->ij", L_reg[k], net.et_rec[k].e_sum)
                            )
                            if train_w_bottom:
                                et_bot_k = net.et_bottom[k]
                                assert et_bot_k is not None
                                grad_acc[f"w_bottom.{k}"].add_(
                                    torch.einsum("bi,bij->ij", L_reg[k], et_bot_k.e_sum)
                                )

                    optimizer.zero_grad()
                    for name, p in trainable_params:
                        g = grad_acc[name] / num_active
                        if name.startswith("w_rec."):
                            layer_idx = int(name.split(".")[1])
                            g = g * net.get_rec_mask(layer_idx)
                        p.grad = g

                    if grad_clip > 0.0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for _, p in trainable_params], grad_clip
                        )
                    optimizer.step()

                    for k in range(L):
                        mask_k = net.get_rec_mask(k)
                        net.w_rec[k].mul_(mask_k)
                        w_rec_eff[k] = net.w_rec[k] * mask_k

            if train:
                for g_buf in grad_acc.values():
                    g_buf.zero_()
                for k in range(L):
                    net.et_rec[k].e_sum.zero_()
                    if train_w_bottom:
                        et_bot_k = net.et_bottom[k]
                        assert et_bot_k is not None
                        et_bot_k.e_sum.zero_()

            for k in range(L):
                win_spikes[k].zero_()
            win_valid_steps.zero_()

    denom_f = max(1.0, total_valid_frames)
    out: Dict[str, float] = {
        "loss_reg": total_loss_reg / max(1, reg_window_count),
        "valid_frames": total_valid_frames,
    }
    for k in range(L):
        f_av_k = spike_counts[k] / valid_steps_per_sample
        out[f"fr_l{k + 1}_hz"] = float(f_av_k.mean().item() * (1000.0 / cfg.dt))
        if k in supervised_layers:
            out[f"ce_l{k + 1}"] = ce_loss_sum[k] / denom_f
            out[f"acc61_l{k + 1}"] = 100.0 * correct_61[k] / denom_f
            out[f"acc39_l{k + 1}"] = 100.0 * correct_39[k] / denom_f
    return out


def run_epoch(
    net,
    readouts: SupervisedEPropReadouts,
    loader: DataLoader,
    optimizer: Optional[torch.optim.Optimizer],
    phn61_to_39: torch.Tensor,
    readout_mode: str = "all",
    grad_clip: float = 1.0,
    log_every: int = 50,
) -> Dict[str, float]:
    is_train = optimizer is not None
    L = net.n_layers
    supervised_layers = list(range(L)) if readout_mode == "all" else [L - 1]

    ce_sums = [0.0 for _ in range(L)]
    acc61_sums = [0.0 for _ in range(L)]
    acc39_sums = [0.0 for _ in range(L)]
    fr_sums = [0.0 for _ in range(L)]
    reg_sum = 0.0
    total_frames = 0.0
    n_batches = 0
    t0 = time.time()

    for b_idx, batch in enumerate(loader, start=1):
        res = forward_batch_supervised_eprop(
            net=net,
            readouts=readouts,
            optimizer=optimizer,
            features=batch["features"],
            mask=batch["mask"],
            labels_61=batch["frame_labels_61"],
            phn61_to_39=phn61_to_39,
            train=is_train,
            readout_mode=readout_mode,
            grad_clip=grad_clip,
        )
        vf = res["valid_frames"]
        total_frames += vf
        reg_sum += res["loss_reg"]
        n_batches += 1
        for k in range(L):
            fr_sums[k] += res[f"fr_l{k + 1}_hz"]
            if k in supervised_layers:
                ce_sums[k] += res[f"ce_l{k + 1}"] * vf
                acc61_sums[k] += res[f"acc61_l{k + 1}"] * vf
                acc39_sums[k] += res[f"acc39_l{k + 1}"] * vf

        if is_train and (b_idx % log_every == 0 or b_idx == len(loader)):
            elapsed = time.time() - t0
            acc_str = ", ".join(f"L{k+1}:{res[f'acc39_l{k+1}']:.1f}%" for k in supervised_layers)
            fr_str = ", ".join(f"L{k+1}:{res[f'fr_l{k+1}_hz']:.1f}" for k in range(L))
            print(
                f"    [{b_idx:04d}/{len(loader):04d}] ({elapsed/b_idx:.2f}s/b) "
                f"| CE(top): {res[f'ce_l{L}']:.4f} | Acc39({acc_str}) | FR[Hz]({fr_str})"
            )

    summary: Dict[str, float] = {
        "loss_reg": reg_sum / max(1, n_batches),
        "elapsed_sec": time.time() - t0,
    }
    for k in range(L):
        summary[f"fr_l{k + 1}_hz"] = fr_sums[k] / max(1, n_batches)
        if k in supervised_layers:
            summary[f"ce_l{k + 1}"] = ce_sums[k] / max(1.0, total_frames)
            summary[f"acc61_l{k + 1}"] = acc61_sums[k] / max(1.0, total_frames)
            summary[f"acc39_l{k + 1}"] = acc39_sums[k] / max(1.0, total_frames)
    return summary


def compute_scheduled_lr(base_lr: float, epoch: int, lr_decay_every: int, lr_decay: float) -> float:
    if lr_decay_every <= 0:
        return base_lr
    num_decays = (epoch - 1) // lr_decay_every
    return base_lr * (lr_decay ** num_decays)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Supervised Framewise E-prop SNN on TIMIT.")
    parser.add_argument("--timit_dir", type=str, required=True, help="Preprocessed TIMIT directory (timit_v1)")
    parser.add_argument("--hpeprop_dir", type=str, required=True, help="Path to Code/HP_E-prop")
    parser.add_argument("--save_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--resume", type=str, default="", help="Optional path to checkpoint (.pt) to resume from")
    parser.add_argument("--feature_type", type=str, default="fbank", choices=["fbank", "mfcc"])
    parser.add_argument("--n_layers", type=int, default=3)
    parser.add_argument("--n_hidden", type=int, default=512)
    parser.add_argument("--tau_mem_min", type=float, default=10.0)
    parser.add_argument("--tau_mem_max", type=float, default=40.0)
    parser.add_argument("--tau_alif_min", type=float, default=100.0)
    parser.add_argument("--tau_alif_max", type=float, default=300.0)
    parser.add_argument("--alif_ratio_min", type=float, default=0.5)
    parser.add_argument("--alif_ratio_max", type=float, default=0.8)
    parser.add_argument("--rec_sparsity", type=float, default=0.9)
    parser.add_argument("--frame_repeat_ms", type=float, default=5.0)
    parser.add_argument("--update_interval_ms", type=float, default=100.0)
    parser.add_argument("--refractory_ms", type=float, default=5.0)
    parser.add_argument("--c_reg", type=float, default=10.0)
    parser.add_argument("--f_target_hz", type=float, default=30.0)
    parser.add_argument("--eprop_mode", type=str, default="symmetric", choices=["symmetric", "random"])
    parser.add_argument("--readout_mode", type=str, default="all", choices=["all", "last"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr_decay_every", type=int, default=5)
    parser.add_argument("--lr_decay", type=float, default=0.5)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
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

    from dataset import TimitDataset, load_phoneme_mappings, timit_collate_fn  # type: ignore
    from model import HPEPropConfig, HPEPropNetwork  # type: ignore

    device = args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    phn_meta = load_phoneme_mappings(args.timit_dir)
    n_classes = int(phn_meta["num_classes_61"])  # 61
    phn61_to_39 = torch.from_numpy(phn_meta["phn61_to_39"]).to(device=device, dtype=torch.long)

    train_set = TimitDataset(args.timit_dir, split="train", feature_type=args.feature_type)
    dev_set = TimitDataset(args.timit_dir, split="develop", feature_type=args.feature_type)
    test_set = TimitDataset(args.timit_dir, split="test", feature_type=args.feature_type)

    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        collate_fn=timit_collate_fn, num_workers=2, pin_memory=(device == "cuda"), generator=gen,
    )
    dev_loader = DataLoader(
        dev_set, batch_size=args.batch_size, shuffle=False,
        collate_fn=timit_collate_fn, num_workers=2, pin_memory=(device == "cuda"),
    )
    test_loader = DataLoader(
        test_set, batch_size=args.batch_size, shuffle=False,
        collate_fn=timit_collate_fn, num_workers=2, pin_memory=(device == "cuda"),
    )

    resume_ckpt = None
    if args.resume:
        if not os.path.isfile(args.resume):
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = HPEPropConfig.from_dict(resume_ckpt["config"], device=device)
        cfg.epochs = args.epochs
        cfg.save_dir = os.path.abspath(args.save_dir)
    else:
        cfg = HPEPropConfig(
            processed_timit_dir=os.path.abspath(args.timit_dir),
            feature_type=args.feature_type,
            n_in=train_set.feature_dim,
            n_layers=args.n_layers,
            n_hidden=args.n_hidden,
            loss_type="cpc",  # extract_hcp_podcast.py との完全互換のため
            alif_ratio_min=args.alif_ratio_min,
            alif_ratio_max=args.alif_ratio_max,
            rec_sparsity=args.rec_sparsity,
            tau_mem_min=args.tau_mem_min,
            tau_mem_max=args.tau_mem_max,
            tau_alif_min=args.tau_alif_min,
            tau_alif_max=args.tau_alif_max,
            tau_r=2.0,
            tau_d=5.0,
            frame_repeat_ms=args.frame_repeat_ms,
            update_interval_ms=args.update_interval_ms,
            refractory_ms=args.refractory_ms,
            c_reg=args.c_reg,
            f_target_hz=args.f_target_hz,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            lr_decay_every=args.lr_decay_every,
            lr_decay=args.lr_decay,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            seed=args.seed,
            save_dir=os.path.abspath(args.save_dir),
            device=device,
        )

    net = HPEPropNetwork(cfg).to(device)
    readouts = SupervisedEPropReadouts(
        layer_sizes=net.layer_sizes,
        n_classes=n_classes,
        eprop_mode=args.eprop_mode,
        device=device,
        dtype=cfg.dtype,
    ).to(device)

    L = net.n_layers
    supervised_layers = list(range(L)) if args.readout_mode == "all" else [L - 1]
    opt_params: List[nn.Parameter] = []
    for k in range(L):
        opt_params.append(net.w_rec[k])
        if not cfg.freeze_w_bottom:
            opt_params.append(net.w_bottom[k])
        if k in supervised_layers:
            opt_params.append(readouts.w_cls[k])
            opt_params.append(readouts.b_cls[k])

    optimizer = torch.optim.Adam(
        opt_params, lr=args.lr, eps=cfg.adam_eps, weight_decay=args.weight_decay
    )

    start_epoch = 1
    best_dev_acc39 = -1.0
    history: List[Dict] = []

    if resume_ckpt is not None:
        net.load_state_dict(resume_ckpt["model_state_dict"])
        readouts.load_state_dict(resume_ckpt["cls_state_dict"])
        if "optimizer_state_dict" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        best_dev_acc39 = float(resume_ckpt.get("dev_acc39_top", -1.0))

        hist_path = os.path.join(args.save_dir, "history.json")
        if os.path.isfile(hist_path):
            with open(hist_path, "r", encoding="utf-8") as f:
                history = json.load(f)
            history = [h for h in history if int(h.get("epoch", 0)) < start_epoch]

        print(
            f"[Resumed] Loaded {args.resume} (epoch={start_epoch - 1}, "
            f"best_dev_acc39_top={best_dev_acc39:.2f}%). Continuing from Epoch {start_epoch:02d} -> {args.epochs:02d}."
        )
    else:
        print(
            f"Initialized Supervised E-prop {L}L{args.n_hidden} on {device} | "
            f"eprop_mode={args.eprop_mode}, readout_mode={args.readout_mode}, n_classes={n_classes} | "
            f"tau_mem={[round(x, 1) for x in cfg.tau_mems]}, tau_alif={[round(x, 1) for x in cfg.tau_alifs]}, "
            f"alif_ratios={[round(x, 2) for x in cfg.alif_ratios]}"
        )

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "task": "supervised_framewise_phoneme_eprop",
        "eprop_mode": args.eprop_mode,
        "readout_mode": args.readout_mode,
        "n_classes": n_classes,
        "resumed_from": os.path.abspath(args.resume) if args.resume else "",
        **cfg.to_serializable_dict(),
    }
    with open(os.path.join(args.save_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    for ep in range(start_epoch, args.epochs + 1):
        lr_now = compute_scheduled_lr(args.lr, ep, args.lr_decay_every, args.lr_decay)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        print(f"\n--- Epoch {ep:02d}/{args.epochs:02d} (lr={lr_now:.2e}) ---")
        tr = run_epoch(net, readouts, train_loader, optimizer, phn61_to_39, args.readout_mode, args.grad_clip)
        dv = run_epoch(net, readouts, dev_loader, None, phn61_to_39, args.readout_mode, args.grad_clip)

        dev_top_acc39 = dv[f"acc39_l{L}"]
        is_best = dev_top_acc39 > best_dev_acc39
        if is_best:
            best_dev_acc39 = dev_top_acc39
            torch.save(
                {
                    "epoch": ep,
                    "config": cfg.to_serializable_dict(),
                    "model_state_dict": net.state_dict(),
                    "cls_state_dict": readouts.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "dev_acc39_top": dev_top_acc39,
                    "dev_metrics": dv,
                },
                os.path.join(args.save_dir, "best_model.pt"),
            )

        rec = {"epoch": ep, "lr": lr_now, "train": tr, "dev": dv, "is_best": is_best}
        history.append(rec)
        with open(os.path.join(args.save_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

        tr_str = ", ".join(f"L{k+1}:{tr[f'acc39_l{k+1}']:.2f}%" for k in supervised_layers)
        dv_str = ", ".join(f"L{k+1}:{dv[f'acc39_l{k+1}']:.2f}%" for k in supervised_layers)
        fr_str = ", ".join(f"L{k+1}:{tr[f'fr_l{k+1}_hz']:.1f}" for k in range(L))
        print(
            f"Epoch {ep:02d}/{args.epochs:02d} ({(tr['elapsed_sec']+dv['elapsed_sec'])/60:.1f} min) | "
            f"Train Acc39({tr_str}), FR({fr_str}) | Dev Acc39({dv_str}) {'[BEST]' if is_best else ''}"
        )

    # Best checkpoint で Core Test を評価
    best_ckpt = torch.load(os.path.join(args.save_dir, "best_model.pt"), map_location=device, weights_only=False)
    net.load_state_dict(best_ckpt["model_state_dict"])
    readouts.load_state_dict(best_ckpt["cls_state_dict"])
    te = run_epoch(net, readouts, test_loader, None, phn61_to_39, args.readout_mode, args.grad_clip)
    te_str = ", ".join(f"L{k+1}:{te[f'acc39_l{k+1}']:.2f}%" for k in supervised_layers)
    print(f"\n=== Core Test Framewise Evaluation (Best Epoch={best_ckpt['epoch']}) ===")
    print(f"  Test Acc39({te_str})")
    with open(os.path.join(args.save_dir, "test_eval.json"), "w", encoding="utf-8") as f:
        json.dump({"best_epoch": best_ckpt["epoch"], "test": te}, f, indent=2, ensure_ascii=False)
    print(f"[Done] Saved to: {os.path.abspath(args.save_dir)}")


if __name__ == "__main__":
    main()
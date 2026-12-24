#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-layer HP E-prop / HCP E-prop (Hierarchical Contrastive Predictive E-prop)
Stage-1 Training Script for TIMIT.

Supports:
  - Arbitrary cortical layers L >= 1
  - Self-supervised objective selection (`--loss_type mse` or `--loss_type cpc`)
  - HCP E-prop options (`--cpc_horizons`, `--cpc_target_mode`, `--cpc_temperature`,
    `--cpc_neg_intra`, `--cpc_neg_guard`, `--cpc_neg_buf_len`, `--cpc_no_cross_neg`,
    `--cpc_static_only`)
  - Legacy MSE HP E-prop options (`--pred_horizon_frames`, `--direct_w_top`, etc.)
  - Symmetric E-prop (`--symmetric_eprop`) vs Random-B
  - Optional freezing of feedforward input weights (`--freeze_w_bottom`)
  - Configurable per-layer membrane/adaptation/synaptic time constants and ALIF ratios
  - Timestamped save directories, checkpointing (compatible with `eval_ctc_z_bar_bar.py`),
    resume training, LR scheduling, JSON history logging, and learning curve plotting.

Usage (HCP E-prop, 2 layers):
    python3 src/train.py \
        --timit_dir Code/HP_E-prop/data/processed/timit_v1 \
        --loss_type cpc --cpc_horizons "2,4,6;4,8,12" --cpc_target_mode hierarchical \
        --cpc_temperature 0.1 --cpc_neg_intra 16 --cpc_neg_guard 4 \
        --feature_type fbank --input_scale 1.0 --n_layers 2 --n_hidden 512 \
        --symmetric_eprop --w_top_init_scale 0.1 --epochs 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from dataset import build_timit_dataloaders, load_preprocess_meta
from model import HPEPropConfig, HPEPropNetwork, parse_cpc_horizons_str


def save_checkpoint(
    path: str,
    model: HPEPropNetwork,
    epoch: int,
    best_metric: float,
    cfg: HPEPropConfig,
) -> None:
    """モデル・オプティマイザ・ハイパーパラメータをチェックポイントとして保存する (eval_ctc 互換)"""
    payload = {
        "epoch": epoch,
        "best_metric": best_metric,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": model.optimizer.state_dict(),
        "config": cfg.to_serializable_dict(),
    }
    torch.save(payload, path)


def save_training_curves(
    history: Dict[str, List[float]],
    n_layers: int,
    f_target_hz: float,
    loss_type: str,
    out_path: str,
) -> None:
    """Train/Dev の予測損失・CPC Accuracy (CPC時)・発火率正則化損失・平均発火率の推移をプロット保存する"""
    epochs = history["epoch"]
    if not epochs:
        return

    is_cpc = (loss_type == "cpc")
    n_rows = 4 if is_cpc else 3
    fig, axes = plt.subplots(n_rows, 1, figsize=(9, 3.2 * n_rows), sharex=True)

    # 1. Layer-1 loss (Train vs Dev)
    axes[0].plot(epochs, history["train_e0"], marker="o", markersize=3, label="Train E0")
    if history.get("dev_e0"):
        axes[0].plot(epochs, history["dev_e0"], marker="s", markersize=3, linestyle="--", label="Dev E0")
    axes[0].set_ylabel("InfoNCE L1 (E0)" if is_cpc else "Input Pred Loss (E0)")
    title_prefix = "HCP E-prop (CPC)" if is_cpc else "HP E-prop (MSE)"
    axes[0].set_title(f"{title_prefix} Training Curves ({n_layers} layers)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2. Higher-layer losses & Reg loss
    for k in range(1, n_layers):
        axes[1].plot(epochs, history[f"train_e{k}"], label=f"Train E{k}")
        if is_cpc and history.get(f"dev_e{k}"):
            axes[1].plot(epochs, history[f"dev_e{k}"], linestyle="--", label=f"Dev E{k}")
    axes[1].plot(epochs, history["train_reg"], linestyle=":", color="black", label="Train Reg")
    axes[1].set_ylabel("Higher InfoNCE / Reg" if is_cpc else "Higher E / Reg Loss")
    axes[1].legend(ncol=min(4, max(2, n_layers * 2)), fontsize=8)
    axes[1].grid(True, alpha=0.3)

    if is_cpc:
        # 3. CPC Top-1 Accuracy per layer
        for k in range(n_layers):
            axes[2].plot(epochs, history[f"train_acc_l{k + 1}"], label=f"Train Acc L{k + 1} [%]")
            if history.get(f"dev_acc_l{k + 1}"):
                axes[2].plot(epochs, history[f"dev_acc_l{k + 1}"], linestyle="--", label=f"Dev Acc L{k + 1} [%]")
        axes[2].set_ylabel("CPC Top-1 Acc [%]")
        axes[2].legend(ncol=min(4, n_layers * 2), fontsize=8)
        axes[2].grid(True, alpha=0.3)
        fr_ax = axes[3]
    else:
        fr_ax = axes[2]

    # Last panel: Firing rates per layer
    for k in range(n_layers):
        fr_ax.plot(epochs, history[f"train_fr_l{k + 1}"], label=f"FR L{k + 1} [Hz]")
    fr_ax.axhline(f_target_hz, color="red", linestyle="--", linewidth=1.0, label=f"Target ({f_target_hz:.1f} Hz)")
    fr_ax.set_xlabel("Epoch")
    fr_ax.set_ylabel("Firing Rate [Hz]")
    fr_ax.legend(ncol=min(4, n_layers + 1), fontsize=8)
    fr_ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def train_timit(cfg: HPEPropConfig) -> HPEPropNetwork:
    """TIMIT データセットを用いた多層 HP E-prop / HCP E-prop の自己教師あり本学習ループ"""
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not cfg.resume:
        base_dir = cfg.save_dir.rstrip("/\\")
        cfg.save_dir = f"{base_dir}_{run_timestamp}"

    os.makedirs(cfg.save_dir, exist_ok=True)

    # 再現用のハイパーパラメータ・前処理メタ情報・実行環境を config.json に保存
    config_payload = cfg.to_serializable_dict()
    config_payload["run_timestamp"] = run_timestamp
    config_payload["command"] = " ".join(sys.argv)
    config_payload["torch_version"] = torch.__version__
    config_payload["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        config_payload["cuda_device_name"] = torch.cuda.get_device_name(0)
    config_payload["preprocess_meta"] = load_preprocess_meta(cfg.processed_timit_dir)

    config_path = os.path.join(cfg.save_dir, "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2, ensure_ascii=False)

    L = cfg.n_layers
    is_cpc = (cfg.loss_type == "cpc")
    device = torch.device(cfg.device)
    upd_desc = (
        f"{cfg.update_interval_steps * cfg.dt:g}ms"
        if cfg.update_interval_steps is not None
        else "end-of-batch"
    )
    eprop_mode = "symmetric(B=W_top^T)" if cfg.symmetric_eprop else "random_B"
    w_bot_mode = "frozen" if cfg.freeze_w_bottom else "trainable"

    if is_cpc:
        obj_desc = (
            f"loss=cpc(target={cfg.cpc_target_mode}, horizons={cfg.cpc_horizons}, "
            f"tau={cfg.cpc_temperature:g}, neg_intra={cfg.cpc_neg_intra}, "
            f"guard={cfg.cpc_neg_guard}, buf={cfg.cpc_neg_buf_len}, "
            f"cross_neg={cfg.cpc_use_cross_neg}, static_only={cfg.cpc_static_only}, "
            f"center={cfg.cpc_center_target}(m={cfg.cpc_center_momentum:g}))"
        )
    else:
        horizon_desc = (
            f"{cfg.pred_horizon_frames}f({cfg.pred_horizon_steps}steps)"
            if cfg.pred_horizon_frames > 0
            else "1step"
        )
        w_top_mode = "direct_only" if cfg.direct_w_top else "full(direct+indirect)"
        obj_desc = f"loss=mse(horizon={horizon_desc}, w_top={w_top_mode})"

    print(
        f"Initializing {L}-layer {'HCP' if is_cpc else 'HP'} E-prop on {cfg.device} | "
        f"{obj_desc} | mode={eprop_mode} | w_bottom={w_bot_mode} | w_top_init={cfg.w_top_init_scale:g} | "
        f"feature={cfg.feature_type} (dim={cfg.n_in}, scale={cfg.input_scale:g}) | "
        f"sizes={cfg.layer_sizes} | rec_sparsity={cfg.rec_sparsity} | "
        f"alif_ratios={[round(x, 2) for x in cfg.alif_ratios]} | "
        f"tau_mem={[round(x, 1) for x in cfg.tau_mems]} | "
        f"tau_alif={[round(x, 1) for x in cfg.tau_alifs]} | "
        f"tau_r={[round(x, 1) for x in cfg.tau_rs]} | "
        f"tau_d={[round(x, 1) for x in cfg.tau_ds]} | "
        f"update={upd_desc} | batch_size={cfg.batch_size} | "
        f"lr={cfg.lr}, c_reg={cfg.c_reg}, f_target={cfg.f_target_hz}Hz | "
        f"save_dir={cfg.save_dir}"
    )

    train_loader, dev_loader, _test_loader = build_timit_dataloaders(
        processed_dir=cfg.processed_timit_dir,
        feature_type=cfg.feature_type,
        batch_size=cfg.batch_size,
        pin_memory=(device.type == "cuda"),
        seed=cfg.seed,
    )
    model = HPEPropNetwork(cfg).to(device)

    start_epoch = 1
    best_metric = float("inf")

    history: Dict[str, List[float]] = {
        "epoch": [],
        "lr": [],
        "train_reg": [],
        "dev_reg": [],
        "epoch_sec": [],
    }
    for k in range(L):
        history[f"train_e{k}"] = []
        history[f"train_fr_l{k + 1}"] = []
        history[f"dev_e{k}"] = []
        history[f"dev_fr_l{k + 1}"] = []
        if is_cpc:
            history[f"train_acc_l{k + 1}"] = []
            history[f"dev_acc_l{k + 1}"] = []

    history_path = os.path.join(cfg.save_dir, "history.json")

    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            model.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_metric = float(ckpt.get("best_metric", float("inf")))
        if os.path.isfile(history_path):
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f)
        print(f"[Resumed] {cfg.resume} (starting from epoch {start_epoch}, best_metric={best_metric:.5f})")

    for epoch in range(start_epoch, cfg.epochs + 1):
        t_ep = time.time()

        # 学習率減衰 (指定時)
        if cfg.lr_decay_every > 0 and epoch > 1 and (epoch - 1) % cfg.lr_decay_every == 0:
            for pg in model.optimizer.param_groups:
                pg["lr"] *= cfg.lr_decay
            print(f"[LR Decay] Epoch {epoch:02d} -> lr={model.optimizer.param_groups[0]['lr']:.6g}")

        current_lr = model.optimizer.param_groups[0]["lr"]

        # --- Training ---
        tr_e = [0.0 for _ in range(L)]
        tr_fr = [0.0 for _ in range(L)]
        tr_acc = [0.0 for _ in range(L)]
        tr_reg = 0.0
        num_batches = len(train_loader)

        for batch_idx, batch in enumerate(train_loader, start=1):
            feats = batch["features"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            out = model.forward_batch(feats, mask=mask, train=True, return_spikes=False)
            for k in range(L):
                tr_e[k] += out[f"loss_e{k}"].item()
                tr_fr[k] += out[f"fr_l{k + 1}_hz"].item()
                if is_cpc:
                    tr_acc[k] += out[f"acc_l{k + 1}"].item()
            tr_reg += out["loss_reg"].item()

            if batch_idx % 50 == 0 or batch_idx == num_batches:
                elapsed = time.time() - t_ep
                sec_per_batch = elapsed / batch_idx
                e_str = " | ".join(f"E{k}:{out[f'loss_e{k}'].item():.4f}" for k in range(L))
                fr_str = ", ".join(f"L{k + 1}:{out[f'fr_l{k + 1}_hz'].item():.1f}" for k in range(L))
                acc_part = ""
                if is_cpc:
                    acc_str = ", ".join(f"L{k + 1}:{out[f'acc_l{k + 1}'].item():.1f}%" for k in range(L))
                    acc_part = f" | Acc({acc_str})"
                print(
                    f"  Epoch {epoch:02d} [{batch_idx:04d}/{num_batches:04d}] ({sec_per_batch:.2f}s/b) | "
                    f"{e_str}{acc_part} | Reg:{out['loss_reg'].item():.5f} | FR[Hz]({fr_str})"
                )

        tr_e = [v / max(1, num_batches) for v in tr_e]
        tr_fr = [v / max(1, num_batches) for v in tr_fr]
        tr_acc = [v / max(1, num_batches) for v in tr_acc]
        tr_reg /= max(1, num_batches)

        # --- Validation ---
        has_dev = len(dev_loader) > 0
        dv_e = [0.0 for _ in range(L)]
        dv_fr = [0.0 for _ in range(L)]
        dv_acc = [0.0 for _ in range(L)]
        dv_reg = 0.0

        if has_dev:
            for batch in dev_loader:
                feats = batch["features"].to(device, non_blocking=True)
                mask = batch["mask"].to(device, non_blocking=True)

                out = model.forward_batch(feats, mask=mask, train=False, return_spikes=False)
                for k in range(L):
                    dv_e[k] += out[f"loss_e{k}"].item()
                    dv_fr[k] += out[f"fr_l{k + 1}_hz"].item()
                    if is_cpc:
                        dv_acc[k] += out[f"acc_l{k + 1}"].item()
                dv_reg += out["loss_reg"].item()
            dv_e = [v / len(dev_loader) for v in dv_e]
            dv_fr = [v / len(dev_loader) for v in dv_fr]
            dv_acc = [v / len(dev_loader) for v in dv_acc]
            dv_reg /= len(dev_loader)

        ep_sec = time.time() - t_ep

        # --- History 記録 ---
        history["epoch"].append(float(epoch))
        history["lr"].append(float(current_lr))
        history["train_reg"].append(tr_reg)
        history["epoch_sec"].append(ep_sec)
        for k in range(L):
            history[f"train_e{k}"].append(tr_e[k])
            history[f"train_fr_l{k + 1}"].append(tr_fr[k])
            if is_cpc:
                history[f"train_acc_l{k + 1}"].append(tr_acc[k])
        if has_dev:
            history["dev_reg"].append(dv_reg)
            for k in range(L):
                history[f"dev_e{k}"].append(dv_e[k])
                history[f"dev_fr_l{k + 1}"].append(dv_fr[k])
                if is_cpc:
                    history[f"dev_acc_l{k + 1}"].append(dv_acc[k])

        # --- チェックポイント保存 ---
        if is_cpc:
            monitor_metric = (sum(dv_e) / L) if has_dev else (sum(tr_e) / L)
        else:
            monitor_metric = dv_e[0] if has_dev else tr_e[0]

        is_best = monitor_metric < best_metric
        if is_best:
            best_metric = monitor_metric
            save_checkpoint(os.path.join(cfg.save_dir, "best_model.pt"), model, epoch, best_metric, cfg)

        save_checkpoint(os.path.join(cfg.save_dir, "last_model.pt"), model, epoch, best_metric, cfg)
        if cfg.save_every > 0 and epoch % cfg.save_every == 0:
            save_checkpoint(
                os.path.join(cfg.save_dir, f"epoch_{epoch:02d}.pt"), model, epoch, best_metric, cfg
            )

        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        save_training_curves(
            history, L, cfg.f_target_hz, cfg.loss_type, os.path.join(cfg.save_dir, "training_curves.png")
        )

        # --- エポックサマリ表示 ---
        e_sum_str = ", ".join(f"E{k}:{tr_e[k]:.4f}" for k in range(L))
        fr_sum_str = ", ".join(f"L{k + 1}:{tr_fr[k]:.1f}" for k in range(L))
        tr_acc_part = ""
        if is_cpc:
            tr_acc_str = ", ".join(f"L{k + 1}:{tr_acc[k]:.1f}%" for k in range(L))
            tr_acc_part = f", Acc({tr_acc_str})"
        msg = (
            f"Epoch {epoch:02d}/{cfg.epochs:02d} ({ep_sec / 60.0:.1f} min) | "
            f"Train {e_sum_str}{tr_acc_part}, Reg:{tr_reg:.5f}, FR[Hz]({fr_sum_str})"
        )
        if has_dev:
            dv_str = ", ".join(f"E{k}:{dv_e[k]:.4f}" for k in range(L))
            dv_acc_part = ""
            if is_cpc:
                dv_acc_str = ", ".join(f"L{k + 1}:{dv_acc[k]:.1f}%" for k in range(L))
                dv_acc_part = f", Acc({dv_acc_str})"
            msg += f" | Dev {dv_str}{dv_acc_part}"
        if is_best:
            msg += " [BEST]"
        print(msg)

    print(f"\nTraining finished. Best model saved to: {os.path.join(cfg.save_dir, 'best_model.pt')}")
    return model


def parse_args() -> argparse.Namespace:
    default_cfg = HPEPropConfig()
    parser = argparse.ArgumentParser(description="Train multi-layer HP E-prop / HCP E-prop on TIMIT.")
    parser.add_argument("--timit_dir", type=str, default=default_cfg.processed_timit_dir)
    parser.add_argument("--feature_type", type=str, default=default_cfg.feature_type, choices=["mfcc", "fbank"])
    parser.add_argument("--input_scale", type=float, default=default_cfg.input_scale, help="Input feature scaling factor")
    parser.add_argument("--loss_type", type=str, default=default_cfg.loss_type, choices=["mse", "cpc"], help="Self-supervised objective: 'mse' (HP E-prop) or 'cpc' (HCP E-prop)")
    parser.add_argument("--n_layers", type=int, default=default_cfg.n_layers, help="Number of cortical layers (arbitrary L >= 1)")
    parser.add_argument("--n_hidden", type=int, default=default_cfg.n_hidden, help="Neurons per layer")
    parser.add_argument(
        "--layer_sizes",
        type=str,
        default="",
        help="Optional comma-separated sizes per layer, e.g. '512,512,512'",
    )
    parser.add_argument("--alif_ratio_min", type=float, default=default_cfg.alif_ratio_min)
    parser.add_argument("--alif_ratio_max", type=float, default=default_cfg.alif_ratio_max)
    parser.add_argument("--rec_sparsity", type=float, default=default_cfg.rec_sparsity)
    parser.add_argument(
        "--symmetric_eprop",
        action="store_true",
        help="Use Symmetric E-prop (B = W_top^T) instead of fixed random B",
    )
    parser.add_argument(
        "--freeze_w_bottom",
        action="store_true",
        help="Freeze feedforward weights w_bottom at random initialization",
    )
    parser.add_argument(
        "--w_top_init_scale",
        type=float,
        default=default_cfg.w_top_init_scale,
        help="Initialization scale for w_top / w_top_cpc",
    )
    parser.add_argument(
        "--direct_w_top",
        action="store_true",
        help="(MSE mode) Update w_top using only the direct local prediction error gradient",
    )

    # HCP E-prop (CPC) 専用引数
    parser.add_argument(
        "--cpc_horizons",
        type=str,
        default="",
        help="(CPC mode) Semicolon-separated horizon frames per layer, e.g. '2,4,6;4,8,12' (empty=auto)",
    )
    parser.add_argument(
        "--cpc_target_mode",
        type=str,
        default=default_cfg.cpc_target_mode,
        choices=["hierarchical", "input", "bu_current"],
        help="(CPC mode) Target for higher layers: 'hierarchical' (lower z_bar_bar), 'input', or 'bu_current' (W_bottom*z_bar_bar)",
    )
    parser.add_argument("--cpc_temperature", type=float, default=default_cfg.cpc_temperature, help="(CPC mode) InfoNCE temperature tau")
    parser.add_argument("--cpc_neg_intra", type=int, default=default_cfg.cpc_neg_intra, help="(CPC mode) Intra-utterance past negatives")
    parser.add_argument("--cpc_neg_guard", type=int, default=default_cfg.cpc_neg_guard, help="(CPC mode) Guard frames before positive")
    parser.add_argument("--cpc_neg_buf_len", type=int, default=default_cfg.cpc_neg_buf_len, help="(CPC mode) Past ring buffer length [frames]")
    parser.add_argument("--cpc_no_cross_neg", action="store_true", help="(CPC mode) Disable cross-utterance in-batch negatives")
    parser.add_argument("--cpc_static_only", action="store_true", help="(CPC mode) Restrict input target to static channels only")
    parser.add_argument("--cpc_center_target", action="store_true", help="(CPC mode) Subtract online EMA mean from target before L2 normalization")
    parser.add_argument("--cpc_center_momentum", type=float, default=default_cfg.cpc_center_momentum, help="(CPC mode) EMA momentum for online target centering")

    # 因果的 Masked Predictive Coding 専用引数 (Stage-1 学習時のみ有効)
    parser.add_argument("--mask_time_prob", type=float, default=None, help="Causal time-mask target probability (e.g. 0.15)")
    parser.add_argument("--mask_time_len", type=int, default=None, help="Causal time-mask max consecutive frames (e.g. 4)")
    parser.add_argument("--mask_freq_prob", type=float, default=None, help="Causal freq-mask probability per utterance (e.g. 0.50)")
    parser.add_argument("--mask_freq_width", type=int, default=None, help="Causal freq-mask max band width in base channels (e.g. 8)")
    parser.add_argument("--mask_mode", type=str, default=None, choices=["precision", "zero_input"], help="Causal mask mode")

    parser.add_argument("--frame_repeat_ms", type=float, default=default_cfg.frame_repeat_ms)
    parser.add_argument(
        "--pred_horizon_frames",
        type=int,
        default=default_cfg.pred_horizon_frames,
        help="(MSE mode) Causal future prediction horizon in frames for Layer 1",
    )
    parser.add_argument(
        "--update_interval_ms",
        type=float,
        default=default_cfg.update_interval_ms,
        help="Online weight update interval [ms] (<=0 for end-of-batch)",
    )
    parser.add_argument("--refractory_ms", type=float, default=default_cfg.refractory_ms)
    parser.add_argument("--tau_mem_min", type=float, default=default_cfg.tau_mem_min)
    parser.add_argument("--tau_mem_max", type=float, default=default_cfg.tau_mem_max)
    parser.add_argument("--tau_alif_min", type=float, default=default_cfg.tau_alif_min)
    parser.add_argument("--tau_alif_max", type=float, default=default_cfg.tau_alif_max)
    parser.add_argument("--tau_r", type=float, default=default_cfg.tau_r)
    parser.add_argument("--tau_d", type=float, default=default_cfg.tau_d)
    parser.add_argument("--tau_r_min", type=float, default=None)
    parser.add_argument("--tau_r_max", type=float, default=None)
    parser.add_argument("--tau_d_min", type=float, default=None)
    parser.add_argument("--tau_d_max", type=float, default=None)
    parser.add_argument("--c_reg", type=float, default=default_cfg.c_reg)
    parser.add_argument("--f_target_hz", type=float, default=default_cfg.f_target_hz)
    parser.add_argument("--batch_size", type=int, default=default_cfg.batch_size)
    parser.add_argument("--epochs", type=int, default=default_cfg.epochs)
    parser.add_argument("--lr", type=float, default=default_cfg.lr)
    parser.add_argument("--lr_decay_every", type=int, default=default_cfg.lr_decay_every)
    parser.add_argument("--lr_decay", type=float, default=default_cfg.lr_decay)
    parser.add_argument("--save_dir", type=str, default=default_cfg.save_dir)
    parser.add_argument("--save_every", type=int, default=default_cfg.save_every)
    parser.add_argument("--resume", type=str, default=default_cfg.resume)
    parser.add_argument("--seed", type=int, default=default_cfg.seed)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    parsed_layer_sizes: Optional[Tuple[int, ...]] = None
    if args.layer_sizes.strip():
        parsed_layer_sizes = tuple(int(x.strip()) for x in args.layer_sizes.split(",") if x.strip())
        n_layers = len(parsed_layer_sizes)
    else:
        n_layers = args.n_layers

    parsed_cpc_horizons = parse_cpc_horizons_str(args.cpc_horizons, n_layers)

    config = HPEPropConfig(
        processed_timit_dir=args.timit_dir,
        feature_type=args.feature_type,
        input_scale=args.input_scale,
        loss_type=args.loss_type,
        n_layers=n_layers,
        n_hidden=args.n_hidden,
        layer_sizes=parsed_layer_sizes,
        alif_ratio_min=args.alif_ratio_min,
        alif_ratio_max=args.alif_ratio_max,
        rec_sparsity=args.rec_sparsity,
        symmetric_eprop=args.symmetric_eprop,
        freeze_w_bottom=args.freeze_w_bottom,
        w_top_init_scale=args.w_top_init_scale,
        direct_w_top=args.direct_w_top,
        cpc_horizons=parsed_cpc_horizons,
        cpc_target_mode=args.cpc_target_mode,
        cpc_temperature=args.cpc_temperature,
        cpc_neg_intra=args.cpc_neg_intra,
        cpc_neg_guard=args.cpc_neg_guard,
        cpc_neg_buf_len=args.cpc_neg_buf_len,
        cpc_use_cross_neg=(not args.cpc_no_cross_neg),
        cpc_static_only=args.cpc_static_only,
        cpc_center_target=args.cpc_center_target,
        cpc_center_momentum=args.cpc_center_momentum,
        mask_time_prob=args.mask_time_prob,
        mask_time_len=args.mask_time_len,
        mask_freq_prob=args.mask_freq_prob,
        mask_freq_width=args.mask_freq_width,
        mask_mode=args.mask_mode,
        frame_repeat_ms=args.frame_repeat_ms,
        pred_horizon_frames=args.pred_horizon_frames,
        update_interval_ms=args.update_interval_ms,
        refractory_ms=args.refractory_ms,
        tau_mem_min=args.tau_mem_min,
        tau_mem_max=args.tau_mem_max,
        tau_alif_min=args.tau_alif_min,
        tau_alif_max=args.tau_alif_max,
        tau_r=args.tau_r,
        tau_d=args.tau_d,
        tau_r_min=args.tau_r_min,
        tau_r_max=args.tau_r_max,
        tau_d_min=args.tau_d_min,
        tau_d_max=args.tau_d_max,
        c_reg=args.c_reg,
        f_target_hz=args.f_target_hz,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        lr_decay_every=args.lr_decay_every,
        lr_decay=args.lr_decay,
        save_dir=args.save_dir,
        save_every=args.save_every,
        resume=args.resume,
        seed=args.seed,
    )
    train_timit(config)
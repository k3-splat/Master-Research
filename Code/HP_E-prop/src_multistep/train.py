#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-layer Hierarchical Predictive E-prop (HP E-prop) Stage-1 Training Script for TIMIT.

Supports:
  - Arbitrary cortical layers
  - Causal multi-frame future prediction horizon (`--pred_horizon_frames`)
  - Symmetric E-prop (`--symmetric_eprop`, B_k = W^{top, k}^T) vs Random-B
  - Optional freezing of feedforward input weights (`--freeze_w_bottom`)
  - Configurable top-down weight initialization scale (`--w_top_init_scale`, e.g. 0.0)
  - Direct-only top-down weight update (`--direct_w_top`)
  - Configurable per-layer membrane/adaptation/synaptic time constants
    (`--tau_mem_min/max`, `--tau_alif_min/max`, `--tau_r_min/max`, `--tau_d_min/max`)
    and ALIF ratios (`--alif_ratio_min/max`)
  - Unified `input_scale` via HPEPropConfig
  - Automatic recording of dataset `preprocess_meta.json` into `config.json`
  - Timestamped save directories, checkpointing (compatible with `eval_ctc_z_bar_bar.py`),
    resume training, LR scheduling, JSON history logging, and learning curve plotting.

Usage:
    python3 src/train.py \
        --timit_dir Code/HP_E-prop/data/processed/timit_v1 \
        --feature_type fbank --input_scale 1.0 --n_layers 2 --n_hidden 512 \
        --symmetric_eprop --w_top_init_scale 0.0 --direct_w_top \
        --tau_r_min 2.0 --tau_r_max 5.0 --tau_d_min 5.0 --tau_d_max 20.0 \
        --pred_horizon_frames 3 --epochs 3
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
from model import HPEPropConfig, HPEPropNetwork


def save_checkpoint(
    path: str,
    model: HPEPropNetwork,
    epoch: int,
    best_metric: float,
    cfg: HPEPropConfig,
) -> None:
    """モデル・オプティマイザ・ハイパーパラメータをチェックポイントとして保存する (eval_ctc.py 互換)"""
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
    out_path: str,
) -> None:
    """Train/Dev の予測誤差・発火率正則化損失・平均発火率の推移をプロット保存する"""
    epochs = history["epoch"]
    if not epochs:
        return

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)

    # 1. Input prediction error E0 (Train vs Dev)
    axes[0].plot(epochs, history["train_e0"], marker="o", markersize=3, label="Train E0")
    if history.get("dev_e0"):
        axes[0].plot(epochs, history["dev_e0"], marker="s", markersize=3, linestyle="--", label="Dev E0")
    axes[0].set_ylabel("Input Pred Loss (E0)")
    axes[0].set_title(f"HP E-prop Training Curves ({n_layers} layers)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2. Higher-layer prediction errors E1..E_{L-1} & Reg loss
    for k in range(1, n_layers):
        axes[1].plot(epochs, history[f"train_e{k}"], label=f"Train E{k}")
    axes[1].plot(epochs, history["train_reg"], linestyle=":", color="black", label="Train Reg")
    axes[1].set_ylabel("Higher E / Reg Loss")
    axes[1].legend(ncol=min(4, n_layers), fontsize=8)
    axes[1].grid(True, alpha=0.3)

    # 3. Firing rates per layer
    for k in range(n_layers):
        axes[2].plot(epochs, history[f"train_fr_l{k + 1}"], label=f"FR L{k + 1} [Hz]")
    axes[2].axhline(f_target_hz, color="red", linestyle="--", linewidth=1.0, label=f"Target ({f_target_hz:.1f} Hz)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Firing Rate [Hz]")
    axes[2].legend(ncol=min(4, n_layers + 1), fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def train_timit(cfg: HPEPropConfig) -> HPEPropNetwork:
    """TIMIT データセットを用いた多層 HP E-prop の自己教師あり本学習ループ"""
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    # 新規学習時は save_dir に実行日時を付与してユニーク化 (--resume 時は既存ディレクトリをそのまま使用)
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
    device = torch.device(cfg.device)
    upd_desc = (
        f"{cfg.update_interval_steps * cfg.dt:g}ms"
        if cfg.update_interval_steps is not None
        else "end-of-batch"
    )
    horizon_desc = (
        f"{cfg.pred_horizon_frames}f({cfg.pred_horizon_steps}steps)"
        if cfg.pred_horizon_frames > 0
        else "1step"
    )
    eprop_mode = "symmetric(B=W_top^T)" if cfg.symmetric_eprop else "random_B"
    w_bot_mode = "frozen" if cfg.freeze_w_bottom else "trainable"
    w_top_mode = "direct_only" if cfg.direct_w_top else "full(direct+indirect)"
    print(
        f"Initializing {L}-layer HP E-prop on {cfg.device} | "
        f"mode={eprop_mode} | w_bottom={w_bot_mode} | w_top={w_top_mode} (init={cfg.w_top_init_scale:g}) | "
        f"feature={cfg.feature_type} (dim={cfg.n_in}, scale={cfg.input_scale:g}) | "
        f"sizes={cfg.layer_sizes} | rec_sparsity={cfg.rec_sparsity} | "
        f"alif_ratios={[round(x, 2) for x in cfg.alif_ratios]} | "
        f"horizon={horizon_desc} | "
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
        tr_reg = 0.0
        num_batches = len(train_loader)

        for batch_idx, batch in enumerate(train_loader, start=1):
            feats = batch["features"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            out = model.forward_batch(feats, mask=mask, train=True, return_spikes=False)
            for k in range(L):
                tr_e[k] += out[f"loss_e{k}"].item()
                tr_fr[k] += out[f"fr_l{k + 1}_hz"].item()
            tr_reg += out["loss_reg"].item()

            if batch_idx % 50 == 0 or batch_idx == num_batches:
                elapsed = time.time() - t_ep
                sec_per_batch = elapsed / batch_idx
                e_str = " | ".join(f"E{k}:{out[f'loss_e{k}'].item():.4f}" for k in range(L))
                fr_str = ", ".join(f"L{k + 1}:{out[f'fr_l{k + 1}_hz'].item():.1f}" for k in range(L))
                print(
                    f"  Epoch {epoch:02d} [{batch_idx:04d}/{num_batches:04d}] ({sec_per_batch:.2f}s/b) | "
                    f"{e_str} | Reg:{out['loss_reg'].item():.5f} | FR[Hz]({fr_str})"
                )

        tr_e = [v / max(1, num_batches) for v in tr_e]
        tr_fr = [v / max(1, num_batches) for v in tr_fr]
        tr_reg /= max(1, num_batches)

        # --- Validation ---
        has_dev = len(dev_loader) > 0
        dv_e = [0.0 for _ in range(L)]
        dv_fr = [0.0 for _ in range(L)]
        dv_reg = 0.0

        if has_dev:
            for batch in dev_loader:
                feats = batch["features"].to(device, non_blocking=True)
                mask = batch["mask"].to(device, non_blocking=True)

                out = model.forward_batch(feats, mask=mask, train=False, return_spikes=False)
                for k in range(L):
                    dv_e[k] += out[f"loss_e{k}"].item()
                    dv_fr[k] += out[f"fr_l{k + 1}_hz"].item()
                dv_reg += out["loss_reg"].item()
            dv_e = [v / len(dev_loader) for v in dv_e]
            dv_fr = [v / len(dev_loader) for v in dv_fr]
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
        if has_dev:
            history["dev_reg"].append(dv_reg)
            for k in range(L):
                history[f"dev_e{k}"].append(dv_e[k])
                history[f"dev_fr_l{k + 1}"].append(dv_fr[k])

        # --- チェックポイント保存 ---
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
            history, L, cfg.f_target_hz, os.path.join(cfg.save_dir, "training_curves.png")
        )

        # --- エポックサマリ表示 ---
        e_sum_str = ", ".join(f"E{k}:{tr_e[k]:.4f}" for k in range(L))
        fr_sum_str = ", ".join(f"L{k + 1}:{tr_fr[k]:.1f}" for k in range(L))
        msg = (
            f"Epoch {epoch:02d}/{cfg.epochs:02d} ({ep_sec / 60.0:.1f} min) | "
            f"Train {e_sum_str}, Reg:{tr_reg:.5f}, FR[Hz]({fr_sum_str})"
        )
        if has_dev:
            dv_str = ", ".join(f"E{k}:{dv_e[k]:.4f}" for k in range(L))
            msg += f" | Dev {dv_str}"
        if is_best:
            msg += " [BEST]"
        print(msg)

    print(f"\nTraining finished. Best model saved to: {os.path.join(cfg.save_dir, 'best_model.pt')}")
    return model


def parse_args() -> argparse.Namespace:
    default_cfg = HPEPropConfig()
    parser = argparse.ArgumentParser(description="Train multi-layer HP E-prop on TIMIT.")
    parser.add_argument("--timit_dir", type=str, default=default_cfg.processed_timit_dir)
    parser.add_argument("--feature_type", type=str, default=default_cfg.feature_type, choices=["mfcc", "fbank"])
    parser.add_argument("--input_scale", type=float, default=default_cfg.input_scale, help="Input feature scaling factor")
    parser.add_argument("--n_layers", type=int, default=default_cfg.n_layers, help="Number of cortical layers")
    parser.add_argument("--n_hidden", type=int, default=default_cfg.n_hidden, help="Neurons per layer")
    parser.add_argument(
        "--layer_sizes",
        type=str,
        default="",
        help="Optional comma-separated sizes per layer, e.g. '256,128,128,128'",
    )
    parser.add_argument("--alif_ratio_min", type=float, default=default_cfg.alif_ratio_min)
    parser.add_argument("--alif_ratio_max", type=float, default=default_cfg.alif_ratio_max)
    parser.add_argument("--rec_sparsity", type=float, default=default_cfg.rec_sparsity)
    parser.add_argument(
        "--symmetric_eprop",
        action="store_true",
        help="Use Symmetric E-prop (B_k = W_top_k^T) instead of fixed random B_k",
    )
    parser.add_argument(
        "--freeze_w_bottom",
        action="store_true",
        help="Freeze feedforward weights w_bottom at random initialization (train only w_rec and w_top)",
    )
    parser.add_argument(
        "--w_top_init_scale",
        type=float,
        default=default_cfg.w_top_init_scale,
        help="Initialization scale for w_top (0.0 for zero-init to prevent early L2 silencing)",
    )
    parser.add_argument(
        "--direct_w_top",
        action="store_true",
        help="Update w_top using only the direct local prediction error gradient (-e^{(k)} z_bar_bar^T)",
    )
    parser.add_argument("--frame_repeat_ms", type=float, default=default_cfg.frame_repeat_ms)
    parser.add_argument(
        "--pred_horizon_frames",
        type=int,
        default=default_cfg.pred_horizon_frames,
        help="Causal future prediction horizon in frames for Layer 1 (0=legacy 1-step, e.g. 3=30ms ahead)",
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
    parser.add_argument("--tau_r", type=float, default=default_cfg.tau_r, help="Uniform synaptic rise time constant [ms] (used when --tau_r_min/max omitted)")
    parser.add_argument("--tau_d", type=float, default=default_cfg.tau_d, help="Uniform synaptic decay time constant [ms] (used when --tau_d_min/max omitted)")
    parser.add_argument("--tau_r_min", type=float, default=None, help="Layer-1 synaptic rise time constant [ms]")
    parser.add_argument("--tau_r_max", type=float, default=None, help="Top-layer synaptic rise time constant [ms]")
    parser.add_argument("--tau_d_min", type=float, default=None, help="Layer-1 synaptic decay time constant [ms]")
    parser.add_argument("--tau_d_max", type=float, default=None, help="Top-layer synaptic decay time constant [ms]")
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

    config = HPEPropConfig(
        processed_timit_dir=args.timit_dir,
        feature_type=args.feature_type,
        input_scale=args.input_scale,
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
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage-1 Self-Supervised Training Script for Predictive E-prop on TIMIT.

Usage:
    python3 src/train_predictive_eprop.py \
        --feature_type fbank --input_scale 0.1 \
        --n_rec 1024 --rec_sparsity 0.90 --pred_horizon_frames 0 \
        --t_delay_ms 100.0 --ou_sigma 0.01 --lambda_reg 10.0 \
        --batch_size 8 --epochs 3 --lr 0.0003 --lr_decay_every 2 --lr_decay 0.5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from dataset import build_timit_dataloaders, load_preprocess_meta
from predictive_eprop_model import PredictiveEPropConfig, PredictiveEPropNetwork


def save_checkpoint(
    path: str,
    model: PredictiveEPropNetwork,
    epoch: int,
    best_metric: float,
    cfg: PredictiveEPropConfig,
) -> None:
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
    f_target_hz: float,
    out_path: str,
) -> None:
    epochs = history["epoch"]
    if not epochs:
        return

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)

    axes[0].plot(epochs, history["train_e0"], marker="o", markersize=3, label="Train E0")
    if history.get("dev_e0"):
        axes[0].plot(epochs, history["dev_e0"], marker="s", markersize=3, linestyle="--", label="Dev E0")
    axes[0].set_ylabel("Input Pred Loss (E0)")
    axes[0].set_title("Predictive E-prop Training Curves")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_reg"], marker="o", markersize=3, color="tab:green", label="Train Reg")
    if history.get("dev_reg"):
        axes[1].plot(epochs, history["dev_reg"], marker="s", markersize=3, linestyle="--", color="tab:olive", label="Dev Reg")
    axes[1].set_ylabel("Reg Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, history["train_fr"], marker="o", markersize=3, label="Train FR [Hz]")
    if history.get("dev_fr"):
        axes[2].plot(epochs, history["dev_fr"], marker="s", markersize=3, linestyle="--", label="Dev FR [Hz]")
    axes[2].axhline(f_target_hz, color="red", linestyle="--", linewidth=1.0, label=f"Target ({f_target_hz:.1f} Hz)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Firing Rate [Hz]")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def train_predictive_eprop(cfg: PredictiveEPropConfig) -> PredictiveEPropNetwork:
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not cfg.resume:
        base_dir = cfg.save_dir.rstrip("/\\")
        cfg.save_dir = f"{base_dir}_{run_timestamp}"

    os.makedirs(cfg.save_dir, exist_ok=True)

    config_payload = cfg.to_serializable_dict()
    config_payload["model_type"] = "predictive_eprop"
    config_payload["run_timestamp"] = run_timestamp
    config_payload["command"] = " ".join(sys.argv)
    config_payload["torch_version"] = torch.__version__
    config_payload["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        config_payload["cuda_device_name"] = torch.cuda.get_device_name(0)
    config_payload["preprocess_meta"] = load_preprocess_meta(cfg.processed_timit_dir)

    with open(os.path.join(cfg.save_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2, ensure_ascii=False)

    device = torch.device(cfg.device)
    upd_desc = (
        f"{cfg.update_interval_steps * cfg.dt:g}ms"
        if cfg.update_interval_steps is not None
        else "end-of-batch"
    )
    horizon_desc = (
        f"{cfg.pred_horizon_frames}f({cfg.pred_horizon_steps}steps)"
        if cfg.pred_horizon_frames > 0
        else "same-step(0f)"
    )
    eprop_mode = "symmetric(B=W_out^T)" if cfg.symmetric_eprop else "random_B"
    print(
        f"Initializing Predictive E-prop on {cfg.device} | "
        f"mode={eprop_mode} | "
        f"feature={cfg.feature_type} (dim={cfg.n_in}, scale={cfg.input_scale:g}) | "
        f"n_rec={cfg.n_rec} (alif_ratio={cfg.alif_ratio:.2f}) | rec_sparsity={cfg.rec_sparsity} | "
        f"g={cfg.input_gain:g} | horizon={horizon_desc} | "
        f"tau_mem={cfg.tau_mem}, tau_alif={cfg.tau_alif}, tau_r={cfg.tau_r}, tau_d={cfg.tau_d} | "
        f"ou_sigma={cfg.ou_sigma:g} | t_delay={upd_desc} | batch_size={cfg.batch_size} | "
        f"lr={cfg.lr}, lambda_reg={cfg.lambda_reg}, f_target={cfg.f_target_hz}Hz | "
        f"save_dir={cfg.save_dir}"
    )

    train_loader, dev_loader, _test_loader = build_timit_dataloaders(
        processed_dir=cfg.processed_timit_dir,
        feature_type=cfg.feature_type,
        batch_size=cfg.batch_size,
        pin_memory=(device.type == "cuda"),
        seed=cfg.seed,
    )
    model = PredictiveEPropNetwork(cfg).to(device)

    start_epoch = 1
    best_metric = float("inf")
    history: Dict[str, List[float]] = {
        "epoch": [],
        "lr": [],
        "train_e0": [],
        "train_reg": [],
        "train_fr": [],
        "dev_e0": [],
        "dev_reg": [],
        "dev_fr": [],
        "epoch_sec": [],
    }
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

        if cfg.lr_decay_every > 0 and epoch > 1 and (epoch - 1) % cfg.lr_decay_every == 0:
            for pg in model.optimizer.param_groups:
                pg["lr"] *= cfg.lr_decay
            print(f"[LR Decay] Epoch {epoch:02d} -> lr={model.optimizer.param_groups[0]['lr']:.6g}")

        current_lr = model.optimizer.param_groups[0]["lr"]

        # --- Training ---
        tr_e0 = 0.0
        tr_reg = 0.0
        tr_fr = 0.0
        num_batches = len(train_loader)

        for batch_idx, batch in enumerate(train_loader, start=1):
            feats = batch["features"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            out = model.forward_batch(feats, mask=mask, train=True, xi=1.0)
            tr_e0 += out["loss_e0"].item()
            tr_reg += out["loss_reg"].item()
            tr_fr += out["fr_hz"].item()

            if batch_idx % 50 == 0 or batch_idx == num_batches:
                elapsed = time.time() - t_ep
                sec_per_batch = elapsed / batch_idx
                print(
                    f"  Epoch {epoch:02d} [{batch_idx:04d}/{num_batches:04d}] ({sec_per_batch:.2f}s/b) | "
                    f"E0:{out['loss_e0'].item():.4f} | Reg:{out['loss_reg'].item():.5f} | "
                    f"FR:{out['fr_hz'].item():.1f}Hz"
                )

        tr_e0 /= max(1, num_batches)
        tr_reg /= max(1, num_batches)
        tr_fr /= max(1, num_batches)

        # --- Validation (Error-Driven phase: xi=1.0, train=False) ---
        has_dev = len(dev_loader) > 0
        dv_e0 = 0.0
        dv_reg = 0.0
        dv_fr = 0.0

        if has_dev:
            for batch in dev_loader:
                feats = batch["features"].to(device, non_blocking=True)
                mask = batch["mask"].to(device, non_blocking=True)

                out = model.forward_batch(feats, mask=mask, train=False, xi=1.0)
                dv_e0 += out["loss_e0"].item()
                dv_reg += out["loss_reg"].item()
                dv_fr += out["fr_hz"].item()
            dv_e0 /= len(dev_loader)
            dv_reg /= len(dev_loader)
            dv_fr /= len(dev_loader)

        ep_sec = time.time() - t_ep

        history["epoch"].append(float(epoch))
        history["lr"].append(float(current_lr))
        history["train_e0"].append(tr_e0)
        history["train_reg"].append(tr_reg)
        history["train_fr"].append(tr_fr)
        history["epoch_sec"].append(ep_sec)
        if has_dev:
            history["dev_e0"].append(dv_e0)
            history["dev_reg"].append(dv_reg)
            history["dev_fr"].append(dv_fr)

        monitor_metric = dv_e0 if has_dev else tr_e0
        is_best = monitor_metric < best_metric
        if is_best:
            best_metric = monitor_metric
            save_checkpoint(os.path.join(cfg.save_dir, "best_model.pt"), model, epoch, best_metric, cfg)

        save_checkpoint(os.path.join(cfg.save_dir, "last_model.pt"), model, epoch, best_metric, cfg)
        if cfg.save_every > 0 and epoch % cfg.save_every == 0:
            save_checkpoint(os.path.join(cfg.save_dir, f"epoch_{epoch:02d}.pt"), model, epoch, best_metric, cfg)

        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        save_training_curves(history, cfg.f_target_hz, os.path.join(cfg.save_dir, "training_curves.png"))

        msg = (
            f"Epoch {epoch:02d}/{cfg.epochs:02d} ({ep_sec / 60.0:.1f} min) | "
            f"Train E0:{tr_e0:.4f}, Reg:{tr_reg:.5f}, FR:{tr_fr:.1f}Hz"
        )
        if has_dev:
            msg += f" | Dev E0:{dv_e0:.4f}, FR:{dv_fr:.1f}Hz"
        if is_best:
            msg += " [BEST]"
        print(msg)

    print(f"\nTraining finished. Best model saved to: {os.path.join(cfg.save_dir, 'best_model.pt')}")
    return model


def parse_args() -> argparse.Namespace:
    default_cfg = PredictiveEPropConfig()
    parser = argparse.ArgumentParser(description="Train Predictive E-prop on TIMIT.")
    parser.add_argument("--timit_dir", type=str, default=default_cfg.processed_timit_dir)
    parser.add_argument("--feature_type", type=str, default=default_cfg.feature_type, choices=["mfcc", "fbank"])
    parser.add_argument("--input_scale", type=float, default=default_cfg.input_scale)
    parser.add_argument("--n_rec", type=int, default=default_cfg.n_rec, help="Number of recurrent neurons")
    parser.add_argument("--alif_ratio", type=float, default=default_cfg.alif_ratio)
    parser.add_argument("--rec_sparsity", type=float, default=default_cfg.rec_sparsity)
    parser.add_argument("--input_gain", type=float, default=default_cfg.input_gain, help="Gain g for W_in and W_fb")
    parser.add_argument(
        "--symmetric_eprop",
        action="store_true",
        help="Use Symmetric E-prop (B = W_out^T) instead of fixed random B",
    )
    parser.add_argument("--frame_repeat_ms", type=float, default=default_cfg.frame_repeat_ms)
    parser.add_argument(
        "--pred_horizon_frames",
        type=int,
        default=default_cfg.pred_horizon_frames,
        help="0=same-step reference (delta=0), >0=causal multi-frame ahead prediction",
    )
    parser.add_argument("--t_delay_ms", type=float, default=default_cfg.t_delay_ms)
    parser.add_argument("--refractory_ms", type=float, default=default_cfg.refractory_ms)
    parser.add_argument("--tau_mem", type=float, default=default_cfg.tau_mem)
    parser.add_argument("--tau_alif", type=float, default=default_cfg.tau_alif)
    parser.add_argument("--tau_r", type=float, default=default_cfg.tau_r)
    parser.add_argument("--tau_d", type=float, default=default_cfg.tau_d)
    parser.add_argument("--ou_sigma", type=float, default=default_cfg.ou_sigma, help="OU noise sigma (0=off)")
    parser.add_argument("--ou_tau", type=float, default=default_cfg.ou_tau)
    parser.add_argument("--lambda_reg", type=float, default=default_cfg.lambda_reg)
    parser.add_argument("--f_target_hz", type=float, default=default_cfg.f_target_hz)
    parser.add_argument("--lambda_w", type=float, default=default_cfg.lambda_w)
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
    config = PredictiveEPropConfig(
        processed_timit_dir=args.timit_dir,
        feature_type=args.feature_type,
        input_scale=args.input_scale,
        n_rec=args.n_rec,
        alif_ratio=args.alif_ratio,
        rec_sparsity=args.rec_sparsity,
        input_gain=args.input_gain,
        symmetric_eprop=args.symmetric_eprop,
        frame_repeat_ms=args.frame_repeat_ms,
        pred_horizon_frames=args.pred_horizon_frames,
        t_delay_ms=args.t_delay_ms,
        refractory_ms=args.refractory_ms,
        tau_mem=args.tau_mem,
        tau_alif=args.tau_alif,
        tau_r=args.tau_r,
        tau_d=args.tau_d,
        ou_sigma=args.ou_sigma,
        ou_tau=args.ou_tau,
        lambda_reg=args.lambda_reg,
        f_target_hz=args.f_target_hz,
        lambda_w=args.lambda_w,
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
    train_predictive_eprop(config)
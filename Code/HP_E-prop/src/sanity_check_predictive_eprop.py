#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sanity Check Script for Predictive E-prop (`predictive_eprop_model.py` + `dataset.py`).

1. sine          : 合成正弦波データを用いたモデル単体の Loss 減少確認
2. timit_overfit : TIMIT の最初の1バッチのみを用いた過学習テスト

Supports causal multi-frame future prediction horizon (`--pred_horizon_frames`)
and reports the zero-prediction baseline E0 for quantitative comparison.

Usage:
    # TIMIT 1-batch overfit test (HP E-prop 比較条件: n_rec=1024, h=3)
    python3 src/sanity_check_predictive_eprop.py \
        --mode timit_overfit --feature_type fbank --input_scale 0.1 \
        --n_rec 1024 --rec_sparsity 0.90 --pred_horizon_frames 3 \
        --t_delay_ms 10.0 --lambda_reg 20.0 --lr 0.0005 --steps 50

    # Synthetic sine wave test
    python3 src/sanity_check_predictive_eprop.py \
        --mode sine --n_rec 300 --rec_sparsity 0.90 --pred_horizon_frames 0 --steps 50
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from dataset import build_timit_dataloaders
from predictive_eprop_model import PredictiveEPropConfig, PredictiveEPropNetwork


def generate_synthetic_sine_batch(
    batch_size: int,
    num_frames: int,
    n_in: int,
    device: str,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """各次元で周波数・位相を少しずらした合成正弦波バッチを生成する"""
    t = torch.linspace(0.0, 2.0 * math.pi, steps=num_frames, device=device, dtype=dtype)
    feats = torch.zeros((batch_size, num_frames, n_in), device=device, dtype=dtype)

    for b in range(batch_size):
        batch_phase = b * (math.pi / max(1, batch_size))
        for d in range(n_in):
            freq = 1.0 + 0.25 * (d % 4)
            phase = batch_phase + 2.0 * math.pi * (d / n_in)
            feats[b, :, d] = 0.5 * torch.sin(freq * t + phase)

    mask = torch.ones((batch_size, num_frames), device=device, dtype=dtype)
    return feats, mask


def compute_zero_pred_e0(
    feats: torch.Tensor,
    mask: Optional[torch.Tensor],
    input_scale: float,
) -> float:
    """予測が恒等的に 0 のときの入力予測損失 E0 ベースラインを計算する"""
    x_scaled = feats * input_scale
    if mask is not None:
        m = mask.unsqueeze(-1)
        valid_frames = mask.sum().clamp(min=1.0).item()
        return 0.5 * (x_scaled * m).pow(2).sum().item() / valid_frames
    total_frames = float(feats.size(0) * feats.size(1))
    return 0.5 * x_scaled.pow(2).sum().item() / max(1.0, total_frames)


def save_learning_curves(
    history: Dict[str, List[float]],
    f_target_hz: float,
    zero_pred_e0: float,
    title: str,
    out_path: str,
) -> None:
    """予測損失 E0、発火率正則化損失 Reg、平均発火率 FR の推移をプロット保存する"""
    steps = list(range(1, len(history["loss_e0"]) + 1))

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)

    # 1. Input prediction loss E0
    axes[0].plot(steps, history["loss_e0"], color="tab:blue", label="Loss E0 (Input Pred)")
    axes[0].axhline(
        zero_pred_e0,
        color="gray",
        linestyle="--",
        linewidth=1.0,
        label=f"Zero-pred E0 ({zero_pred_e0:.3f})",
    )
    axes[0].set_ylabel("Prediction Loss (E0)")
    axes[0].set_title(title)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # 2. Firing-rate regularization loss Reg
    axes[1].plot(steps, history["loss_reg"], color="tab:green", label="Loss Reg")
    axes[1].set_ylabel("Reg Loss")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    # 3. Mean firing rate [Hz]
    axes[2].plot(steps, history["fr_hz"], color="tab:orange", label="Mean FR [Hz]")
    axes[2].axhline(
        f_target_hz,
        color="red",
        linestyle="--",
        linewidth=1.0,
        label=f"Target ({f_target_hz:.1f} Hz)",
    )
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel("Firing Rate [Hz]")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[Saved plot] {out_path}")


def run_overfit_loop(
    model: PredictiveEPropNetwork,
    feats: torch.Tensor,
    mask: Optional[torch.Tensor],
    steps: int,
    log_every: int,
    exp_name: str,
    plot_path: str,
) -> None:
    """同一バッチに対して指定ステップ数の学習を行い、Loss E0・Reg・発火率の推移を検証する"""
    cfg = model.cfg

    scaled_std = (feats * cfg.input_scale).std().item()
    zero_pred_e0 = compute_zero_pred_e0(feats, mask, cfg.input_scale)

    history: Dict[str, List[float]] = {
        "loss_e0": [],
        "loss_reg": [],
        "fr_hz": [],
    }

    update_info = (
        f"t_delay={cfg.update_interval_steps * cfg.dt:g}ms"
        if cfg.update_interval_steps is not None
        else "end-of-batch"
    )
    horizon_info = (
        f"{cfg.pred_horizon_frames}f({cfg.pred_horizon_steps}steps)"
        if cfg.pred_horizon_frames > 0
        else "1step"
    )

    nnz = int(model.rec_mask.sum().item())
    tot = model.rec_mask.numel()
    actual_sparsity = 1.0 - nnz / max(1, tot)

    print(f"\n=== Running Predictive E-prop {exp_name} (horizon={horizon_info}) ===")
    print(
        f"Input shape: {tuple(feats.shape)} | input_scale={cfg.input_scale:g} "
        f"(scaled std={scaled_std:.4f}, zero_pred_E0={zero_pred_e0:.4f}) | "
        f"Device: {cfg.device} | n_rec={cfg.n_rec} (alif_ratio={cfg.alif_ratio:.2f}) | "
        f"g={cfg.input_gain:g} | tau_mem={cfg.tau_mem}, tau_alif={cfg.tau_alif}, "
        f"tau_r={cfg.tau_r}, tau_d={cfg.tau_d} | "
        f"lr={cfg.lr}, lambda_reg={cfg.lambda_reg}, f_target={cfg.f_target_hz}Hz, "
        f"ou_sigma={cfg.ou_sigma:g}, update={update_info}, steps={steps}"
    )
    print(f"Recurrent connectivity | {nnz}/{tot} (sparsity={actual_sparsity:.3f})")

    t_start = time.time()
    for step in range(1, steps + 1):
        out = model.forward_batch(feats, mask=mask, train=True, xi=1.0)

        e0 = out["loss_e0"].item()
        reg = out["loss_reg"].item()
        fr = out["fr_hz"].item()

        if any(math.isnan(v) or math.isinf(v) for v in (e0, reg, fr)):
            raise RuntimeError(f"NaN/Inf detected at step {step}: E0={e0}, Reg={reg}, FR={fr}")

        history["loss_e0"].append(e0)
        history["loss_reg"].append(reg)
        history["fr_hz"].append(fr)

        if step == 1 or step % log_every == 0 or step == steps:
            elapsed = time.time() - t_start
            sec_per_step = elapsed / step
            print(
                f"  Step {step:04d}/{steps:04d} ({sec_per_step:.3f} s/step) | "
                f"E0:{e0:.4f} | Reg:{reg:.5f} | FR:{fr:.1f}Hz"
            )

    total_time = time.time() - t_start
    e0_init, e0_final = history["loss_e0"][0], history["loss_e0"][-1]
    e0_ratio = (e0_final / e0_init) if e0_init > 0 else float("nan")
    e0_vs_zero = (e0_final / zero_pred_e0) if zero_pred_e0 > 0 else float("nan")
    fr_init, fr_final = history["fr_hz"][0], history["fr_hz"][-1]

    print(f"--- Predictive E-prop {exp_name} Summary ({total_time:.2f} s total) ---")
    print(
        f"  Loss E0 : {e0_init:.5f} -> {e0_final:.5f} "
        f"(ratio: {e0_ratio:.3f}, vs zero_pred {zero_pred_e0:.5f}: {e0_vs_zero:.3f})"
    )
    print(f"  Loss Reg: {history['loss_reg'][0]:.5f} -> {history['loss_reg'][-1]:.5f}")
    print(f"  FR [Hz] : {fr_init:.1f} -> {fr_final:.1f}")

    if e0_final < e0_init and e0_final < zero_pred_e0:
        print("  [PASS] Loss E0 decreased below both initial value and zero-prediction baseline.")
    elif e0_final < e0_init:
        print("  [WARN] Loss E0 decreased, but has not beaten the zero-prediction baseline yet.")
    else:
        print("  [WARN] Loss E0 did NOT decrease. Try adjusting lr, input_gain, or lambda_reg.")

    save_learning_curves(
        history=history,
        f_target_hz=cfg.f_target_hz,
        zero_pred_e0=zero_pred_e0,
        title=(
            f"Predictive E-prop Sanity Check: {exp_name} "
            f"(N={cfg.n_rec}, h={horizon_info}, scale={cfg.input_scale:g}, {update_info})"
        ),
        out_path=plot_path,
    )


def parse_args() -> argparse.Namespace:
    default_cfg = PredictiveEPropConfig()
    parser = argparse.ArgumentParser(description="Sanity check for Predictive E-prop.")
    parser.add_argument(
        "--mode",
        type=str,
        default="timit_overfit",
        choices=["sine", "timit_overfit", "both"],
        help="Experiment mode: 'sine', 'timit_overfit', or 'both'",
    )
    parser.add_argument("--timit_dir", type=str, default=default_cfg.processed_timit_dir)
    parser.add_argument("--feature_type", type=str, default=default_cfg.feature_type, choices=["mfcc", "fbank"])
    parser.add_argument("--input_scale", type=float, default=default_cfg.input_scale)
    parser.add_argument("--n_rec", type=int, default=default_cfg.n_rec, help="Number of recurrent neurons")
    parser.add_argument("--alif_ratio", type=float, default=default_cfg.alif_ratio)
    parser.add_argument("--rec_sparsity", type=float, default=default_cfg.rec_sparsity)
    parser.add_argument("--input_gain", type=float, default=default_cfg.input_gain, help="Gain g for W_in and W_fb")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--sine_frames", type=int, default=40)
    parser.add_argument(
        "--pred_horizon_frames",
        type=int,
        default=0,
        help="0=1-step ahead, >0=causal multi-frame ahead prediction",
    )
    parser.add_argument("--t_delay_ms", type=float, default=default_cfg.t_delay_ms)
    parser.add_argument("--tau_mem", type=float, default=default_cfg.tau_mem)
    parser.add_argument("--tau_alif", type=float, default=default_cfg.tau_alif)
    parser.add_argument("--tau_r", type=float, default=default_cfg.tau_r)
    parser.add_argument("--tau_d", type=float, default=default_cfg.tau_d)
    parser.add_argument("--ou_sigma", type=float, default=default_cfg.ou_sigma)
    parser.add_argument("--lambda_reg", type=float, default=default_cfg.lambda_reg)
    parser.add_argument("--f_target_hz", type=float, default=default_cfg.f_target_hz)
    parser.add_argument("--lambda_w", type=float, default=default_cfg.lambda_w)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--lr", type=float, default=default_cfg.lr)
    parser.add_argument("--seed", type=int, default=default_cfg.seed)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cfg = PredictiveEPropConfig(
        processed_timit_dir=args.timit_dir,
        feature_type=args.feature_type,
        input_scale=args.input_scale,
        n_rec=args.n_rec,
        alif_ratio=args.alif_ratio,
        rec_sparsity=args.rec_sparsity,
        input_gain=args.input_gain,
        pred_horizon_frames=args.pred_horizon_frames,
        t_delay_ms=args.t_delay_ms,
        tau_mem=args.tau_mem,
        tau_alif=args.tau_alif,
        tau_r=args.tau_r,
        tau_d=args.tau_d,
        ou_sigma=args.ou_sigma,
        lambda_reg=args.lambda_reg,
        f_target_hz=args.f_target_hz,
        lambda_w=args.lambda_w,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    device = torch.device(cfg.device)
    h_tag = f"h{cfg.pred_horizon_frames}"

    if args.mode in ("sine", "both"):
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

        model_sine = PredictiveEPropNetwork(cfg).to(device)
        feats_sine, mask_sine = generate_synthetic_sine_batch(
            batch_size=cfg.batch_size,
            num_frames=args.sine_frames,
            n_in=cfg.n_in,
            device=cfg.device,
            dtype=cfg.dtype,
        )
        run_overfit_loop(
            model=model_sine,
            feats=feats_sine,
            mask=mask_sine,
            steps=args.steps,
            log_every=args.log_every,
            exp_name="Synthetic Sine Wave",
            plot_path=f"sanity_check_pe_sine_N{cfg.n_rec}_{h_tag}.png",
        )

    if args.mode in ("timit_overfit", "both"):
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

        train_loader, _dev_loader, _test_loader = build_timit_dataloaders(
            processed_dir=cfg.processed_timit_dir,
            feature_type=cfg.feature_type,
            batch_size=cfg.batch_size,
            seed=cfg.seed,
        )
        batch = next(iter(train_loader))
        feats_timit = batch["features"].to(device)
        mask_timit = batch["mask"].to(device)

        model_timit = PredictiveEPropNetwork(cfg).to(device)
        timit_plot_path = f"sanity_check_pe_timit_{cfg.feature_type}_N{cfg.n_rec}_{h_tag}.png"
        run_overfit_loop(
            model=model_timit,
            feats=feats_timit,
            mask=mask_timit,
            steps=args.steps,
            log_every=args.log_every,
            exp_name=f"TIMIT 1-Batch Overfit ({cfg.feature_type})",
            plot_path=timit_plot_path,
        )


if __name__ == "__main__":
    main()
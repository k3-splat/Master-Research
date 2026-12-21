#!/usr/bin/env python3
"""
Diagnose representation collapse (Cause A) and temporal over-smoothing (Cause D)
from extracted 50 Hz Podcast feature HDF5 files.

Metrics per model & layer:
  [Cause A: Dimensional Collapse / Dead Units]
    - Dead(<1e-4)% : % of units with std < 1e-4 (effectively dead)
    - LowVar%      : % of units with std < 1e-2
    - EffRank      : Effective rank = exp(H(p)), where p_i = eig_i / sum(eig)
    - PC90         : Number of principal components explaining 90% of variance
    - Top1%        : Variance explained by PC1 (%)

  [Cause D: Temporal Over-Smoothing / Loss of Fast Modulation]
    - AC_100ms     : Mean unit-wise lag-5 (100 ms) autocorrelation
    - AC_300ms     : Mean unit-wise lag-15 (300 ms) autocorrelation
    - AC_500ms     : Mean unit-wise lag-25 (500 ms) autocorrelation
    - DiffRatio    : Mean(Var(x[t+1]-x[t])) / Mean(Var(x[t])) (higher = faster temporal dynamics)

  [Acoustic Retention Check (if fbank_50hz.h5 exists)]
    - Fbank_R2     : Held-out linear Ridge R^2 reconstructing 123-dim fbank from layer features
"""

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np


def list_layer_keys(h5f: h5py.File) -> List[str]:
    """Collect 2D feature dataset keys (excluding layer_all and spikes)."""
    keys: List[str] = []

    def _visit(name: str, obj: h5py.HLObject) -> None:
        if isinstance(obj, h5py.Dataset) and obj.ndim == 2:
            base = name.split("/")[-1]
            if base == "layer_all" or "spike" in base.lower():
                return
            keys.append(name)

    h5f.visititems(_visit)
    keys.sort()
    return keys


def compute_autocorr(x: np.ndarray, lag: int, active_mask: np.ndarray) -> float:
    """Mean lag-k autocorrelation across active units."""
    if lag <= 0 or lag >= x.shape[0] or not np.any(active_mask):
        return float("nan")
    xa = x[:, active_mask]
    x0 = xa[:-lag]
    x1 = xa[lag:]
    x0 = x0 - x0.mean(axis=0, keepdims=True)
    x1 = x1 - x1.mean(axis=0, keepdims=True)
    num = np.sum(x0 * x1, axis=0)
    den = np.sqrt(np.sum(x0 * x0, axis=0) * np.sum(x1 * x1, axis=0)) + 1e-12
    return float(np.mean(num / den))


def compute_fbank_r2(
    x: np.ndarray,
    fbank: Optional[np.ndarray],
    ridge_alpha: float = 100.0,
    stride: int = 2,
) -> float:
    """Held-out (last 20%) Ridge R^2 predicting fbank from layer representation."""
    if fbank is None:
        return float("nan")
    n = min(x.shape[0], fbank.shape[0])
    xs = x[:n:stride].astype(np.float64)
    ys = fbank[:n:stride].astype(np.float64)

    split = int(xs.shape[0] * 0.8)
    x_tr, x_te = xs[:split], xs[split:]
    y_tr, y_te = ys[:split], ys[split:]

    # Standardize features using train stats
    mu_x = x_tr.mean(axis=0, keepdims=True)
    sd_x = x_tr.std(axis=0, keepdims=True)
    sd_x[sd_x < 1e-6] = 1.0
    x_tr = (x_tr - mu_x) / sd_x
    x_te = (x_te - mu_x) / sd_x

    mu_y = y_tr.mean(axis=0, keepdims=True)
    y_tr_c = y_tr - mu_y
    y_te_c = y_te - mu_y

    d = x_tr.shape[1]
    xtx = x_tr.T @ x_tr + ridge_alpha * np.eye(d, dtype=np.float64)
    xty = x_tr.T @ y_tr_c
    w = np.linalg.solve(xtx, xty)
    y_pred = x_te @ w

    ss_res = np.sum((y_te_c - y_pred) ** 2, axis=0)
    ss_tot = np.sum(y_te_c ** 2, axis=0) + 1e-12
    r2_per_dim = 1.0 - ss_res / ss_tot
    return float(np.mean(r2_per_dim))


def analyze_layer(
    x: np.ndarray,
    fbank: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute Cause A & Cause D metrics for a single (T, D) feature matrix."""
    x = np.asarray(x, dtype=np.float32)
    t_len, dim = x.shape

    std = x.std(axis=0)
    dead_pct = 100.0 * float(np.mean(std < 1e-4))
    low_var_pct = 100.0 * float(np.mean(std < 1e-2))
    active_mask = std >= 1e-4

    # Covariance eigenvalues (exact over all T frames)
    x_c = (x - x.mean(axis=0, keepdims=True)).astype(np.float64)
    cov = (x_c.T @ x_c) / max(t_len - 1, 1)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 0.0)[::-1]  # descending

    total_var = float(np.sum(eigvals))
    if total_var > 0.0:
        p = eigvals / total_var
        p_pos = p[p > 1e-15]
        eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
        cumvar = np.cumsum(p)
        pc90 = float(int(np.searchsorted(cumvar, 0.90)) + 1)
        top1_pct = 100.0 * float(p[0])
    else:
        eff_rank = 0.0
        pc90 = 0.0
        top1_pct = 0.0

    # Temporal smoothing / fast modulation metrics (50 Hz -> 20 ms/frame)
    ac_100 = compute_autocorr(x, lag=5, active_mask=active_mask)   # 100 ms
    ac_300 = compute_autocorr(x, lag=15, active_mask=active_mask)  # 300 ms
    ac_500 = compute_autocorr(x, lag=25, active_mask=active_mask)  # 500 ms

    if np.any(active_mask):
        xa = x[:, active_mask].astype(np.float64)
        var_x = np.var(xa, axis=0)
        var_dx = np.var(np.diff(xa, axis=0), axis=0)
        diff_ratio = float(np.mean(var_dx / (var_x + 1e-12)))
    else:
        diff_ratio = float("nan")

    fbank_r2 = compute_fbank_r2(x, fbank)

    return {
        "dim": float(dim),
        "dead_pct": dead_pct,
        "low_var_pct": low_var_pct,
        "eff_rank": eff_rank,
        "pc90": pc90,
        "top1_pct": top1_pct,
        "ac_100": ac_100,
        "ac_300": ac_300,
        "ac_500": ac_500,
        "diff_ratio": diff_ratio,
        "fbank_r2": fbank_r2,
    }


def load_fbank(features_dir: str) -> Optional[np.ndarray]:
    fbank_path = os.path.join(features_dir, "fbank_50hz.h5")
    if not os.path.isfile(fbank_path):
        return None
    with h5py.File(fbank_path, "r") as f:
        keys = list_layer_keys(f)
        if not keys:
            return None
        return np.asarray(f[keys[0]], dtype=np.float32)


def main() -> None:
    default_dir = (
        "/home/s6326521/Master-Research/Code/comparison_basemodel/data/features_50hz"
    )
    default_models = [
        "hcp_3L512_50hz.h5",
        "hcp_3L512_untrained_50hz.h5",
        "hcp_6L512_libri_10h_tuned_50hz.h5",
        "hcp_6L512_libri_10h_tuned_untrained_50hz.h5",
    ]

    parser = argparse.ArgumentParser(
        description="Diagnose Cause A (collapse) & Cause D (over-smoothing) in 50 Hz .h5 features."
    )
    parser.add_argument("--features_dir", type=str, default=default_dir)
    parser.add_argument(
        "--files",
        nargs="+",
        default=default_models,
        help="List of .h5 filenames (relative to --features_dir) or absolute paths.",
    )
    parser.add_argument(
        "--no_fbank_r2",
        action="store_true",
        help="Skip fbank Ridge reconstruction R^2 to run even faster.",
    )
    args = parser.parse_args()

    fbank = None if args.no_fbank_r2 else load_fbank(args.features_dir)
    if fbank is not None:
        print(f"[INFO] Loaded fbank reference: shape={fbank.shape}")
    else:
        print("[INFO] fbank_50hz.h5 not loaded (skipping Fbank_R2).")

    header = (
        f"{'Model':<38} | {'Layer':<8} | {'Dead%':>5} | {'LowV%':>5} | "
        f"{'EffRk':>6} | {'PC90':>4} | {'Top1%':>5} | "
        f"{'AC100':>5} | {'AC300':>5} | {'AC500':>5} | {'dVar':>5} | {'FbR2':>5}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)

    for fname in args.files:
        fpath = fname if os.path.isabs(fname) else os.path.join(args.features_dir, fname)
        if not os.path.isfile(fpath):
            print(f"[SKIP] Not found: {fpath}")
            continue
        model_label = os.path.basename(fpath).replace("_50hz.h5", "")
        with h5py.File(fpath, "r") as f:
            keys = list_layer_keys(f)
            if not keys:
                print(f"[WARN] No 2D layer datasets found in {fpath}")
                continue
            for k in keys:
                arr = f[k][:]
                m = analyze_layer(arr, fbank=fbank)
                layer_label = k.split("/")[-1]
                print(
                    f"{model_label:<38} | {layer_label:<8} | "
                    f"{m['dead_pct']:5.1f} | {m['low_var_pct']:5.1f} | "
                    f"{m['eff_rank']:6.1f} | {int(m['pc90']):4d} | {m['top1_pct']:5.1f} | "
                    f"{m['ac_100']:5.3f} | {m['ac_300']:5.3f} | {m['ac_500']:5.3f} | "
                    f"{m['diff_ratio']:5.3f} | {m['fbank_r2']:5.3f}"
                )
        print(sep)


if __name__ == "__main__":
    main()
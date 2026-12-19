#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 1: Time-Lagged Ridge Regression Encoding Model (10-Fold Contiguous Block CV with Guard).

Evaluates all layers of all extracted HDF5 feature files simultaneously across all 9 subjects
(1,268 electrodes) on GPU using exact eigendecomposition of X^T X (or exact Cholesky solve
for high-dimensional layers where P >= --eigh_max_dim to avoid cuSOLVER 32-bit workspace limits)
with nested inner CV for per-electrode regularization alpha selection.

Key Leakage Prevention Measures:
  - 10 contiguous temporal blocks (3 min = 9,000 frames each @ 50 Hz).
  - Guard margin (default: 5.0 s = 250 frames) excluded around every train/test and train/val boundary.
  - Strict fold-wise Z-score standardization of X and Y computed on training indices only.
  - Per-electrode optimal alpha selected strictly inside each training fold (nested 3-fold block CV).

Outputs (in --out_dir):
  - summary_table.csv            (model, layer, dim, mean_r, median_r, top10pct_r, max_r, per-subject mean_r)
  - encoding_results.json        (full structured summary & config)
  - encoding_r_per_electrode.npz (exact (1268,) Pearson r per model/layer + subject, ch_name, MNI x/y/z)

Usage:
    python3 run_ridge_encoding.py \
        --ecog_dir /path/to/podcast_ecog_50hz \
        --feature_files /path/to/features_50hz/*.h5 \
        --out_dir /path/to/results/phase1_ridge
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import torch


def load_all_subjects_ecog(
    ecog_dir: str,
) -> Tuple[np.ndarray, List[str], List[str], np.ndarray, Dict[str, Tuple[int, int]]]:
    """
    全被験者の 50 Hz High-Gamma ECoG を (T, C_total) に結合して読み込む。
    全被験者が同一タイムライン (90,000 フレーム) を共有するため、1 回の分解で
    全電極を一括予測できる。
    """
    summary_path = os.path.join(ecog_dir, "dataset_summary.json")
    with open(summary_path, "r", encoding="utf-8") as f:
        ds = json.load(f)

    ys: List[np.ndarray] = []
    elec_subjects: List[str] = []
    elec_names: List[str] = []
    elec_mni: List[List[float]] = []
    sub_slices: Dict[str, Tuple[int, int]] = {}

    offset = 0
    for s_info in ds["subjects"]:
        sub = s_info["subject"]
        npy_path = s_info["out_npy"]
        if not os.path.isfile(npy_path):
            npy_path = os.path.join(ecog_dir, os.path.basename(npy_path))
        y_sub = np.load(npy_path).astype(np.float32)

        meta_path = os.path.join(ecog_dir, f"{sub}_meta.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            s_meta = json.load(f)

        n_ch = y_sub.shape[1]
        ys.append(y_sub)
        sub_slices[sub] = (offset, offset + n_ch)
        offset += n_ch

        for e in s_meta["electrodes"]:
            elec_subjects.append(sub)
            elec_names.append(e["name"])
            elec_mni.append([
                np.nan if e.get("x") is None else float(e["x"]),
                np.nan if e.get("y") is None else float(e["y"]),
                np.nan if e.get("z") is None else float(e["z"]),
            ])

    Y = np.concatenate(ys, axis=1)  # (T, C_total)
    mni_arr = np.asarray(elec_mni, dtype=np.float32)  # (C_total, 3)
    return Y, elec_subjects, elec_names, mni_arr, sub_slices


def make_lag_offsets(
    lag_min_ms: float,
    lag_max_ms: float,
    lag_step_ms: float,
    sfreq_hz: float = 50.0,
) -> List[int]:
    """
    ラグ範囲 [lag_min_ms, lag_max_ms] をフレーム単位オフセットのリストに変換する。
    offset > 0 は過去の音声特徴 (t - offset) が時刻 t の脳活動を予測することを表す。
    """
    step_f = max(1, int(round(lag_step_ms * sfreq_hz / 1000.0)))
    min_f = int(round(lag_min_ms * sfreq_hz / 1000.0))
    max_f = int(round(lag_max_ms * sfreq_hz / 1000.0))
    return list(range(min_f, max_f + 1, step_f))


def build_lagged_matrix_chunk(
    X_base: np.ndarray,
    indices: np.ndarray,
    lag_offsets: List[int],
) -> np.ndarray:
    """
    X_base: (T, D) から指定インデックスに対する時間ラグ展開行列 (len(indices), D * n_lags) を構築する。
    """
    T, D = X_base.shape
    n_lags = len(lag_offsets)
    out = np.empty((len(indices), D * n_lags), dtype=np.float32)
    for k, off in enumerate(lag_offsets):
        src_idx = np.clip(indices - off, 0, T - 1)
        out[:, k * D : (k + 1) * D] = X_base[src_idx]
    return out


def compute_pearson_r_torch(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """列ごとのピアソン相関係数 (C,) を計算する"""
    yt = y_true - y_true.mean(dim=0, keepdim=True)
    yp = y_pred - y_pred.mean(dim=0, keepdim=True)
    num = (yt * yp).sum(dim=0)
    den = torch.sqrt((yt.pow(2).sum(dim=0) * yp.pow(2).sum(dim=0)).clamp(min=1e-12))
    return num / den


@torch.no_grad()
def accumulate_xtx_xty(
    X_base: np.ndarray,
    Y_std_t: torch.Tensor,
    indices: np.ndarray,
    lag_offsets: List[int],
    x_mean: np.ndarray,
    x_std: np.ndarray,
    device: str,
    chunk_size: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    メモリ効率のためチャンク単位でラグ展開・標準化を行い、GPU 上で X^T X (P, P) と X^T Y (P, C) を蓄積する。
    """
    D = X_base.shape[1]
    P = D * len(lag_offsets)
    C = Y_std_t.shape[1]
    XtX = torch.zeros((P, P), device=device, dtype=torch.float32)
    XtY = torch.zeros((P, C), device=device, dtype=torch.float32)

    x_mean_t = torch.from_numpy(x_mean).to(device)  # (1, D)
    x_std_t = torch.from_numpy(x_std).to(device)    # (1, D)

    for s in range(0, len(indices), chunk_size):
        idx_c = indices[s : s + chunk_size]
        X_c = build_lagged_matrix_chunk(X_base, idx_c, lag_offsets)
        X_c_t = torch.from_numpy(X_c).to(device, non_blocking=True)
        X_c_t = (X_c_t.view(-1, len(lag_offsets), D) - x_mean_t.unsqueeze(1)) / x_std_t.unsqueeze(1)
        X_c_t = X_c_t.view(-1, P)

        Y_c_t = Y_std_t[s : s + len(idx_c)]
        XtX.addmm_(X_c_t.t(), X_c_t)
        XtY.addmm_(X_c_t.t(), Y_c_t)
        del X_c_t

    return XtX, XtY


@torch.no_grad()
def predict_from_weights_chunked(
    X_base: np.ndarray,
    indices: np.ndarray,
    lag_offsets: List[int],
    x_mean: np.ndarray,
    x_std: np.ndarray,
    W: torch.Tensor,
    device: str,
    chunk_size: int = 8192,
) -> torch.Tensor:
    """
    重み行列 W (P, C) を使って指定区間をチャンク単位で予測し、(N_test, C) を返す。
    """
    D = X_base.shape[1]
    P = D * len(lag_offsets)
    C = W.shape[1]

    x_mean_t = torch.from_numpy(x_mean).to(device)
    x_std_t = torch.from_numpy(x_std).to(device)

    preds = torch.empty((len(indices), C), device=device, dtype=torch.float32)
    for s in range(0, len(indices), chunk_size):
        idx_c = indices[s : s + chunk_size]
        X_c = build_lagged_matrix_chunk(X_base, idx_c, lag_offsets)
        X_c_t = torch.from_numpy(X_c).to(device, non_blocking=True)
        X_c_t = (X_c_t.view(-1, len(lag_offsets), D) - x_mean_t.unsqueeze(1)) / x_std_t.unsqueeze(1)
        X_c_t = X_c_t.view(-1, P)
        preds[s : s + len(idx_c)] = X_c_t @ W
        del X_c_t

    return preds


@torch.no_grad()
def predict_from_eigh_chunked(
    X_base: np.ndarray,
    indices: np.ndarray,
    lag_offsets: List[int],
    x_mean: np.ndarray,
    x_std: np.ndarray,
    Q: torch.Tensor,
    eigvals: torch.Tensor,
    QtXtY: torch.Tensor,
    alphas_per_elec: torch.Tensor,
    device: str,
    chunk_size: int = 8192,
) -> torch.Tensor:
    """
    電極ごとの最適 alpha (C,) を使って W = Q @ (QtXtY / (eigvals[:, None] + alpha[None, :])) を構成し、
    テスト区間を予測して (N_test, C) を返す。
    """
    scaled = QtXtY / (eigvals.unsqueeze(1) + alphas_per_elec.unsqueeze(0))  # (P, C)
    W = Q @ scaled  # (P, C)
    return predict_from_weights_chunked(
        X_base, indices, lag_offsets, x_mean, x_std, W, device, chunk_size=chunk_size
    )


@torch.no_grad()
def solve_ridge_cholesky_inplace_diag(
    XtX: torch.Tensor,
    diag_idx: torch.Tensor,
    diag_orig: torch.Tensor,
    alpha_val: float,
    rhs: torch.Tensor,
) -> torch.Tensor:
    """
    (XtX + alpha * I) W = rhs を Cholesky 分解で解く。
    VRAM 節約のため XtX の対角成分のみをインプレースで書き換える。
    """
    XtX[diag_idx, diag_idx] = diag_orig + alpha_val
    L, info = torch.linalg.cholesky_ex(XtX)
    if int(info.item()) == 0:
        W = torch.cholesky_solve(rhs, L)
        del L
        return W

    del L
    # 数値誤差で正定値性が崩れた場合のみ微小ジッターを付加して再試行
    for scale in (1e-4, 1e-2, 1e-1):
        jitter = max(alpha_val * scale, 1e-2)
        XtX[diag_idx, diag_idx] = diag_orig + alpha_val + jitter
        L, info = torch.linalg.cholesky_ex(XtX)
        if int(info.item()) == 0:
            W = torch.cholesky_solve(rhs, L)
            del L
            return W
        del L

    # 最終フォールバック
    XtX[diag_idx, diag_idx] = diag_orig + alpha_val
    return torch.linalg.solve(XtX, rhs)


@torch.no_grad()
def evaluate_single_layer_ridge_cv(
    X_base: np.ndarray,
    Y_all: np.ndarray,
    lag_offsets: List[int],
    alphas: np.ndarray,
    n_folds: int = 10,
    guard_frames: int = 250,
    inner_val_folds: int = 3,
    device: str = "cuda",
    eigh_max_dim: int = 20000,
    chunk_size: int = 8192,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    10-fold 時系列連続ブロック CV (境界ガード付き + fold 内 Nested CV による電極別 alpha 選択)。
    P < eigh_max_dim では eigh、P >= eigh_max_dim では Cholesky 分解で厳密解を求める。
    Returns:
      - r_per_elec: (C,) 10-fold 平均ピアソン相関係数
      - r_folds:    (n_folds, C) 各 fold のピアソン相関係数
    """
    T, D = X_base.shape
    P = D * len(lag_offsets)
    C = Y_all.shape[1]
    use_cholesky = P >= eigh_max_dim
    eff_chunk = min(chunk_size, 4096) if use_cholesky else chunk_size

    block_size = T // n_folds
    block_bounds = [(f * block_size, (f + 1) * block_size if f < n_folds - 1 else T) for f in range(n_folds)]

    r_folds = np.zeros((n_folds, C), dtype=np.float32)
    alphas_t = torch.tensor(alphas, device=device, dtype=torch.float32)
    diag_idx = torch.arange(P, device=device) if use_cholesky else None

    for test_f in range(n_folds):
        te_s, te_e = block_bounds[test_f]
        test_idx = np.arange(te_s, te_e, dtype=np.int64)

        # 訓練インデックス (テストブロックの前後 guard_frames を除外)
        guard_s = max(0, te_s - guard_frames)
        guard_e = min(T, te_e + guard_frames)
        train_mask = np.ones(T, dtype=bool)
        train_mask[guard_s:guard_e] = False
        train_idx = np.nonzero(train_mask)[0]

        # 厳密に train_idx のみから標準化統計量を計算
        x_mean = X_base[train_idx].mean(axis=0, keepdims=True).astype(np.float32)
        x_std = np.maximum(X_base[train_idx].std(axis=0, keepdims=True), 1e-6).astype(np.float32)

        Y_tr_raw = Y_all[train_idx]
        y_mean = Y_tr_raw.mean(axis=0, keepdims=True).astype(np.float32)
        y_std = np.maximum(Y_tr_raw.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        Y_tr_std = torch.from_numpy((Y_tr_raw - y_mean) / y_std).to(device)
        Y_te_std = torch.from_numpy((Y_all[test_idx] - y_mean) / y_std).to(device)

        # ---- Nested Inner CV で電極別の最適 alpha を選択 ----
        n_tr = len(train_idx)
        in_step = n_tr // inner_val_folds
        val_scores = torch.zeros((len(alphas), C), device=device, dtype=torch.float32)

        for iv in range(inner_val_folds):
            vs = iv * in_step
            ve = (iv + 1) * in_step if iv < inner_val_folds - 1 else n_tr
            v_pos = np.arange(vs, ve, dtype=np.int64)
            val_idx = train_idx[v_pos]

            v_t_min = int(val_idx[0]) - guard_frames
            v_t_max = int(val_idx[-1]) + guard_frames
            itr_sel = (train_idx < v_t_min) | (train_idx > v_t_max)
            itr_pos = np.nonzero(itr_sel)[0]
            itr_idx = train_idx[itr_pos]

            XtX_in, XtY_in = accumulate_xtx_xty(
                X_base, Y_tr_std[itr_pos], itr_idx, lag_offsets, x_mean, x_std, device, chunk_size=eff_chunk
            )

            x_mean_t = torch.from_numpy(x_mean).to(device)
            x_std_t = torch.from_numpy(x_std).to(device)
            Y_val_true = Y_tr_std[v_pos]

            if not use_cholesky:
                eig_in, Q_in = torch.linalg.eigh(XtX_in)
                eig_in = torch.clamp(eig_in, min=0.0)
                QtXtY_in = Q_in.t() @ XtY_in
                del XtX_in, XtY_in

                XvalQ = torch.empty((len(val_idx), P), device=device, dtype=torch.float32)
                for cs in range(0, len(val_idx), eff_chunk):
                    ic = val_idx[cs : cs + eff_chunk]
                    Xc = build_lagged_matrix_chunk(X_base, ic, lag_offsets)
                    Xc_t = torch.from_numpy(Xc).to(device, non_blocking=True)
                    Xc_t = (Xc_t.view(-1, len(lag_offsets), D) - x_mean_t.unsqueeze(1)) / x_std_t.unsqueeze(1)
                    XvalQ[cs : cs + len(ic)] = Xc_t.view(-1, P) @ Q_in
                    del Xc_t

                for a_i, alpha_val in enumerate(alphas):
                    pred_v = (XvalQ / (eig_in + float(alpha_val)).unsqueeze(0)) @ QtXtY_in
                    val_scores[a_i] += compute_pearson_r_torch(Y_val_true, pred_v)

                del eig_in, Q_in, QtXtY_in, XvalQ
            else:
                assert diag_idx is not None
                diag_orig = XtX_in[diag_idx, diag_idx].clone()
                W_list: List[torch.Tensor] = []
                for alpha_val in alphas:
                    W_a = solve_ridge_cholesky_inplace_diag(
                        XtX_in, diag_idx, diag_orig, float(alpha_val), XtY_in
                    )
                    W_list.append(W_a)
                del XtX_in, XtY_in, diag_orig

                preds_all = torch.empty((len(alphas), len(val_idx), C), device=device, dtype=torch.float32)
                for cs in range(0, len(val_idx), eff_chunk):
                    ic = val_idx[cs : cs + eff_chunk]
                    Xc = build_lagged_matrix_chunk(X_base, ic, lag_offsets)
                    Xc_t = torch.from_numpy(Xc).to(device, non_blocking=True)
                    Xc_t = (Xc_t.view(-1, len(lag_offsets), D) - x_mean_t.unsqueeze(1)) / x_std_t.unsqueeze(1)
                    Xc_flat = Xc_t.view(-1, P)
                    for a_i, W_a in enumerate(W_list):
                        preds_all[a_i, cs : cs + len(ic)] = Xc_flat @ W_a
                    del Xc_t, Xc_flat

                for a_i in range(len(alphas)):
                    val_scores[a_i] += compute_pearson_r_torch(Y_val_true, preds_all[a_i])

                del W_list, preds_all

        best_alpha_idx = val_scores.argmax(dim=0)  # (C,)
        best_alphas = alphas_t[best_alpha_idx]     # (C,)

        # ---- 全訓練データ (9 blocks) で再学習し、テストブロックを予測 ----
        XtX, XtY = accumulate_xtx_xty(
            X_base, Y_tr_std, train_idx, lag_offsets, x_mean, x_std, device, chunk_size=eff_chunk
        )

        if not use_cholesky:
            eigvals, Q = torch.linalg.eigh(XtX)
            eigvals = torch.clamp(eigvals, min=0.0)
            QtXtY = Q.t() @ XtY
            del XtX, XtY

            Y_pred_te = predict_from_eigh_chunked(
                X_base, test_idx, lag_offsets, x_mean, x_std,
                Q, eigvals, QtXtY, best_alphas, device, chunk_size=eff_chunk,
            )
            del eigvals, Q, QtXtY
        else:
            assert diag_idx is not None
            diag_orig = XtX[diag_idx, diag_idx].clone()
            W = torch.empty((P, C), device=device, dtype=torch.float32)
            for a_i_t in torch.unique(best_alpha_idx):
                a_i = int(a_i_t.item())
                elec_mask = best_alpha_idx == a_i
                W[:, elec_mask] = solve_ridge_cholesky_inplace_diag(
                    XtX, diag_idx, diag_orig, float(alphas[a_i]), XtY[:, elec_mask]
                )
            del XtX, XtY, diag_orig

            Y_pred_te = predict_from_weights_chunked(
                X_base, test_idx, lag_offsets, x_mean, x_std, W, device, chunk_size=eff_chunk
            )
            del W

        r_f = compute_pearson_r_torch(Y_te_std, Y_pred_te)
        r_folds[test_f] = r_f.cpu().numpy()

        del Y_pred_te, Y_tr_std, Y_te_std

    r_mean = r_folds.mean(axis=0)
    return r_mean, r_folds


def expand_feature_files(patterns: List[str]) -> List[str]:
    files: List[str] = []
    for p in patterns:
        matched = sorted(glob.glob(p))
        if matched:
            files.extend(matched)
        elif os.path.isfile(p):
            files.append(p)
        else:
            raise FileNotFoundError(f"Feature file or pattern not found: {p}")
    return files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1: Time-lagged Ridge Encoding on Podcast ECoG (50 Hz).")
    parser.add_argument("--ecog_dir", type=str, required=True, help="Directory from prepare_podcast_ecog.py")
    parser.add_argument("--feature_files", type=str, nargs="+", required=True, help="HDF5 feature files (supports globs)")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for encoding results")
    parser.add_argument("--lag_min_ms", type=float, default=-500.0, help="Min lag in ms (default: -500.0)")
    parser.add_argument("--lag_max_ms", type=float, default=500.0, help="Max lag in ms (default: +500.0)")
    parser.add_argument("--lag_step_ms", type=float, default=100.0, help="Lag step in ms (default: 100.0 -> 11 lags)")
    parser.add_argument("--n_folds", type=int, default=10, help="Number of contiguous temporal CV folds (default: 10)")
    parser.add_argument("--guard_sec", type=float, default=5.0, help="Guard margin around fold boundaries in sec (default: 5.0)")
    parser.add_argument("--inner_val_folds", type=int, default=3, help="Inner CV folds for alpha selection (default: 3)")
    parser.add_argument("--alpha_min_exp", type=float, default=1.0, help="Min log10(alpha) (default: 1.0)")
    parser.add_argument("--alpha_max_exp", type=float, default=7.0, help="Max log10(alpha) (default: 7.0)")
    parser.add_argument("--alpha_num", type=int, default=13, help="Number of log-spaced alphas (default: 13)")
    parser.add_argument(
        "--eigh_max_dim",
        type=int,
        default=20000,
        help="Use exact Cholesky solver instead of eigh when lagged_dim >= this threshold (default: 20000)",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.time()

    print("=== [1/3] Loading 50 Hz High-Gamma ECoG across all subjects ===")
    Y_all, elec_subjects, elec_names, elec_mni, sub_slices = load_all_subjects_ecog(args.ecog_dir)
    print(f"  Loaded ECoG: shape={Y_all.shape} across {len(sub_slices)} subjects")

    sfreq_hz = 50.0
    lag_offsets = make_lag_offsets(args.lag_min_ms, args.lag_max_ms, args.lag_step_ms, sfreq_hz=sfreq_hz)
    lag_ms = [off * (1000.0 / sfreq_hz) for off in lag_offsets]
    guard_frames = int(round(args.guard_sec * sfreq_hz))
    alphas = np.logspace(args.alpha_min_exp, args.alpha_max_exp, args.alpha_num)

    print(f"  Lags ({len(lag_offsets)}): {lag_ms} ms")
    print(f"  CV: {args.n_folds}-fold contiguous block | guard={args.guard_sec:.1f}s ({guard_frames} frames) | inner={args.inner_val_folds}-fold")
    print(f"  Alphas ({len(alphas)}): 10^{args.alpha_min_exp:.1f} .. 10^{args.alpha_max_exp:.1f}")
    print(f"  Solver: eigh if P < {args.eigh_max_dim}, else Cholesky")

    feat_files = expand_feature_files(args.feature_files)
    print(f"\n=== [2/3] Running Ridge Encoding on {len(feat_files)} feature files ===")

    results_rows: List[Dict[str, Any]] = []
    r_npz_dict: Dict[str, Any] = {
        "elec_subjects": np.asarray(elec_subjects),
        "elec_names": np.asarray(elec_names),
        "elec_mni": elec_mni,
    }
    sub_list = sorted(sub_slices.keys())

    for h5_path in feat_files:
        model_tag = os.path.splitext(os.path.basename(h5_path))[0].replace("_50hz", "")
        with h5py.File(h5_path, "r") as f:
            layer_names = sorted(f.keys())
            print(f"\n--- Model: {model_tag} ({len(layer_names)} layers) ---")
            for lname in layer_names:
                t_l = time.time()
                X_base = f[lname][:].astype(np.float32)
                if X_base.shape[0] != Y_all.shape[0]:
                    min_t = min(X_base.shape[0], Y_all.shape[0])
                    X_base = X_base[:min_t]
                    Y_use = Y_all[:min_t]
                else:
                    Y_use = Y_all

                lagged_dim = int(X_base.shape[1] * len(lag_offsets))
                solver_tag = "chol" if lagged_dim >= args.eigh_max_dim else "eigh"

                r_mean, _r_folds = evaluate_single_layer_ridge_cv(
                    X_base=X_base,
                    Y_all=Y_use,
                    lag_offsets=lag_offsets,
                    alphas=alphas,
                    n_folds=args.n_folds,
                    guard_frames=guard_frames,
                    inner_val_folds=args.inner_val_folds,
                    device=args.device,
                    eigh_max_dim=args.eigh_max_dim,
                )

                top10_thresh = np.percentile(r_mean, 90)
                top10_r = float(r_mean[r_mean >= top10_thresh].mean())
                row: Dict[str, Any] = {
                    "model": model_tag,
                    "layer": lname,
                    "base_dim": int(X_base.shape[1]),
                    "lagged_dim": lagged_dim,
                    "mean_r": float(r_mean.mean()),
                    "median_r": float(np.median(r_mean)),
                    "top10pct_r": top10_r,
                    "max_r": float(r_mean.max()),
                    "n_r_gt_01": int((r_mean > 0.1).sum()),
                    "n_r_gt_02": int((r_mean > 0.2).sum()),
                    "elapsed_sec": float(time.time() - t_l),
                }
                for sub in sub_list:
                    s0, s1 = sub_slices[sub]
                    row[f"mean_r_{sub}"] = float(r_mean[s0:s1].mean())

                results_rows.append(row)
                r_npz_dict[f"{model_tag}__{lname}"] = r_mean.astype(np.float32)

                print(
                    f"  {model_tag:22s} | {lname:9s} (P={row['lagged_dim']:5d}, {solver_tag}) "
                    f"| mean_r={row['mean_r']:.4f} | top10%={row['top10pct_r']:.4f} "
                    f"| max={row['max_r']:.4f} | r>0.1:{row['n_r_gt_01']:4d} ({row['elapsed_sec']:.1f}s)"
                )

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    print("\n=== [3/3] Saving Results ===")
    csv_path = os.path.join(args.out_dir, "summary_table.csv")
    if results_rows:
        fieldnames = list(results_rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results_rows)

    json_path = os.path.join(args.out_dir, "encoding_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "ecog_dir": os.path.abspath(args.ecog_dir),
                "n_electrodes": int(Y_all.shape[1]),
                "lag_ms": lag_ms,
                "n_folds": args.n_folds,
                "guard_sec": args.guard_sec,
                "inner_val_folds": args.inner_val_folds,
                "alphas": [float(a) for a in alphas],
                "eigh_max_dim": args.eigh_max_dim,
                "total_elapsed_sec": float(time.time() - t_all),
                "rows": results_rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    npz_path = os.path.join(args.out_dir, "encoding_r_per_electrode.npz")
    np.savez_compressed(npz_path, **r_npz_dict)

    print(f"  CSV : {os.path.abspath(csv_path)}")
    print(f"  JSON: {os.path.abspath(json_path)}")
    print(f"  NPZ : {os.path.abspath(npz_path)}")
    print(f"[All Done in {(time.time() - t_all) / 60.0:.1f} min]")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Electrode-Level Localization & 1-to-1 Neuron-to-Node Correspondence Analysis
for HCP E-prop SNN vs. Podcast ECoG.

Implements the analyses requested for fine-grained brain-SNN alignment:
  1. Per-layer max-r electrode (node) identification and Top-K electrode tables,
     with explicit Broca's area (left IFG tri/oper) and Wernicke's area (left STG) tags.
  2. Glass-brain visualization of top electrodes per layer (with max-r highlighted)
     and spatial hierarchy analysis (best-layer brain map & MNI/ROI-hierarchy correlation).
  3. 1-to-1 direct correlation analysis between single SNN neurons (3,072 units across
     L1..L6) and single ECoG electrodes (1,268 nodes) across time lags (-500..+500 ms),
     including ALIF vs. LIF breakdown and optional Trained vs. Untrained comparison.

Usage:
    python3 Code/comparison_basemodel/src/analyze_electrode_and_neuron_correspondence.py \
        --npz Code/comparison_basemodel/results/phase1_ridge_merged_hcp_6L512_libri_10h_stable/encoding_r_per_electrode.npz \
        --roi_csv Code/comparison_basemodel/results/phase1_roi_analysis_merged_hcp_6L512_libri_10h_stable/electrode_roi_assignments.csv \
        --ecog_dir Code/comparison_basemodel/data/processed/podcast_ecog_50hz \
        --hcp_h5 Code/comparison_basemodel/data/processed/features_50hz/hcp_6L512_libri_10h_stable_50hz.h5 \
        --untrained_h5 Code/comparison_basemodel/data/processed/features_50hz/hcp_6L512_libri_10h_stable_untrained_50hz.h5 \
        --config_json Code/HP_E-prop/runs/hcp_eprop_6L512_libri_10h_stable_cpc_intra_10ep_20261223_061549_20261223_061550/config.json \
        --hcp_model hcp_6L512_libri_10h_stable \
        --out_dir Code/comparison_basemodel/results/correspondence_hcp_6L512_libri_10h_stable \
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import torch
from nilearn import plotting


# =============================================================================
# 1. 定数・ユーティリティ
# =============================================================================
ROI_HIERARCHY_ORDER = ["Early_Auditory", "STG", "MTG", "IFG"]
ROI_DISPLAY_NAMES = {
    "Early_Auditory": "Early Aud",
    "STG": "STG (incl. Wernicke)",
    "MTG": "MTG",
    "IFG": "IFG (incl. Broca)",
    "SM": "SM",
    "IPL": "IPL",
    "Other": "Other",
}

BROCA_AAL_LABELS = {"Frontal_Inf_Tri_L", "Frontal_Inf_Oper_L"}
WERNICKE_AAL_LABELS = {"Temporal_Sup_L"}


def get_language_area_tag(atlas_label: str, roi: str) -> str:
    """AAL ラベルからブローカ野・ウェルニッケ野（候補）の注釈タグを付与"""
    lbl = str(atlas_label)
    if lbl in BROCA_AAL_LABELS:
        return "Broca (L-IFG tri/oper)"
    if lbl in WERNICKE_AAL_LABELS:
        return "Wernicke-region (L-STG)"
    if roi == "Early_Auditory":
        return "Early Auditory (Heschl)"
    if roi == "MTG":
        return "MTG (Lexical/Semantic)"
    if roi == "IFG":
        return "IFG (Non-Broca/R-IFG)"
    if roi == "STG":
        return "STG (R-STG/TempPole)"
    return roi


def load_all_subjects_ecog(
    ecog_dir: str,
) -> Tuple[np.ndarray, List[str], List[str], np.ndarray]:
    """run_ridge_encoding.py と同一順序で全被験者の 50 Hz ECoG を (T, C) で読み込む"""
    summary_path = os.path.join(ecog_dir, "dataset_summary.json")
    with open(summary_path, "r", encoding="utf-8") as f:
        ds = json.load(f)

    ys: List[np.ndarray] = []
    elec_subjects: List[str] = []
    elec_names: List[str] = []
    elec_mni: List[List[float]] = []

    for s_info in ds["subjects"]:
        sub = s_info["subject"]
        npy_path = s_info["out_npy"]
        if not os.path.isfile(npy_path):
            npy_path = os.path.join(ecog_dir, os.path.basename(npy_path))
        y_sub = np.load(npy_path).astype(np.float32)

        meta_path = os.path.join(ecog_dir, f"{sub}_meta.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            s_meta = json.load(f)

        ys.append(y_sub)
        for e in s_meta["electrodes"]:
            elec_subjects.append(sub)
            elec_names.append(e["name"])
            elec_mni.append([
                np.nan if e.get("x") is None else float(e["x"]),
                np.nan if e.get("y") is None else float(e["y"]),
                np.nan if e.get("z") is None else float(e["z"]),
            ])

    Y = np.concatenate(ys, axis=1)  # (T, C)
    mni_arr = np.asarray(elec_mni, dtype=np.float32)
    return Y, elec_subjects, elec_names, mni_arr


def load_hcp_layers_from_npz(
    npz_path: str,
    model_prefix: str,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """NPZ から指定モデルの各層 r ベクトルと電極メタ情報を読み込む"""
    data = np.load(npz_path, allow_pickle=False)
    subjects = data["elec_subjects"].astype(str)
    names = data["elec_names"].astype(str)
    mni = data["elec_mni"].astype(np.float32)

    prefix_with_sep = f"{model_prefix}__"
    layers: Dict[str, np.ndarray] = {}
    for k in data.files:
        if k.startswith(prefix_with_sep):
            layer_name = k[len(prefix_with_sep):]
            layers[layer_name] = data[k].astype(np.float32)

    if not layers:
        available = sorted({k.split("__")[0] for k in data.files if "__" in k})
        raise KeyError(
            f"Model '{model_prefix}' not found in {npz_path}. Available models: {available}"
        )
    return layers, subjects, names, mni


def get_sorted_single_layers(layers: Dict[str, np.ndarray]) -> List[str]:
    """layer_01, layer_02, ... を層番号順にソートして返す"""
    single = []
    for k in layers.keys():
        m = re.fullmatch(r"layer_(\d+)", k)
        if m and int(m.group(1)) >= 1:
            single.append((int(m.group(1)), k))
    single.sort(key=lambda x: x[0])
    return [k for _, k in single]


def get_alif_counts(
    n_layers: int,
    layer_sizes: List[int],
    config_json: Optional[str],
) -> List[int]:
    """
    src_cpc/model.py の仕様（先頭 n_alif 個が ALIF、残りが LIF）に従い、
    各層の ALIF ニューロン数を取得する。
    """
    ratios: Optional[List[float]] = None
    if config_json and os.path.isfile(config_json):
        with open(config_json, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if "alif_ratios" in cfg and cfg["alif_ratios"] is not None:
            ratios = [float(x) for x in cfg["alif_ratios"]]
        elif "alif_ratio_min" in cfg and "alif_ratio_max" in cfg:
            rmin, rmax = float(cfg["alif_ratio_min"]), float(cfg["alif_ratio_max"])
            ratios = list(np.linspace(rmin, rmax, n_layers))
    if ratios is None:
        ratios = list(np.linspace(0.5, 0.8, n_layers))
    return [int(round(layer_sizes[k] * ratios[k])) for k in range(n_layers)]


def make_lag_offsets(
    lag_min_ms: float,
    lag_max_ms: float,
    lag_step_ms: float,
    sfreq_hz: float = 50.0,
) -> Tuple[List[int], List[float]]:
    """ラグ範囲をフレーム単位オフセットと ms のリストに変換する（offset > 0: 過去特徴 -> 現在脳活動）"""
    step_f = max(1, int(round(lag_step_ms * sfreq_hz / 1000.0)))
    min_f = int(round(lag_min_ms * sfreq_hz / 1000.0))
    max_f = int(round(lag_max_ms * sfreq_hz / 1000.0))
    offsets = list(range(min_f, max_f + 1, step_f))
    lags_ms = [off * 1000.0 / sfreq_hz for off in offsets]
    return offsets, lags_ms


# =============================================================================
# 2. 解析 A: 各層の max r 電極・上位ノード特定 & 脳マップ可視化
# =============================================================================
def analyze_per_layer_max_and_top_nodes(
    layers: Dict[str, np.ndarray],
    roi_df: pd.DataFrame,
    out_dir: str,
    top_k: int = 20,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """各層の max r 電極および Top-K 電極テーブルを出力"""
    single_layers = get_sorted_single_layers(layers)
    eval_layers = single_layers + (["layer_all"] if "layer_all" in layers else [])

    max_rows = []
    top_rows = []

    for l_name in eval_layers:
        r_vec = layers[l_name]
        order = np.argsort(r_vec)[::-1]
        best_idx = int(order[0])
        best_row = roi_df.iloc[best_idx]

        # 応答電極集合での平均も参考値として記録
        resp_mask = roi_df["is_responsive"].values.astype(bool)
        top10pct_n = max(1, int(round(len(r_vec) * 0.10)))

        max_rows.append({
            "layer": l_name,
            "max_r": float(r_vec[best_idx]),
            "mean_r_all": float(np.mean(r_vec)),
            "top10pct_r": float(np.mean(r_vec[order[:top10pct_n]])),
            "mean_r_responsive": float(np.mean(r_vec[resp_mask])) if resp_mask.any() else np.nan,
            "n_r_gt_010": int(np.sum(r_vec > 0.10)),
            "max_electrode_idx": best_idx,
            "subject": str(best_row["subject"]),
            "channel": str(best_row["channel"]),
            "roi": str(best_row["roi"]),
            "atlas_label": str(best_row["atlas_label"]),
            "language_area": get_language_area_tag(best_row["atlas_label"], best_row["roi"]),
            "mni_x": float(best_row["mni_x"]),
            "mni_y": float(best_row["mni_y"]),
            "mni_z": float(best_row["mni_z"]),
        })

        for rank, idx in enumerate(order[:top_k], start=1):
            row = roi_df.iloc[int(idx)]
            top_rows.append({
                "layer": l_name,
                "rank": rank,
                "r": float(r_vec[idx]),
                "electrode_idx": int(idx),
                "subject": str(row["subject"]),
                "channel": str(row["channel"]),
                "roi": str(row["roi"]),
                "atlas_label": str(row["atlas_label"]),
                "language_area": get_language_area_tag(row["atlas_label"], row["roi"]),
                "mni_x": float(row["mni_x"]),
                "mni_y": float(row["mni_y"]),
                "mni_z": float(row["mni_z"]),
            })

    df_max = pd.DataFrame(max_rows)
    df_top = pd.DataFrame(top_rows)
    df_max.to_csv(os.path.join(out_dir, "layer_max_r_electrodes.csv"), index=False)
    df_top.to_csv(os.path.join(out_dir, f"layer_top{top_k}_electrodes.csv"), index=False)
    return df_max, df_top


def plot_top_nodes_per_layer_brainmap(
    layers: Dict[str, np.ndarray],
    roi_df: pd.DataFrame,
    out_path: str,
    top_k: int = 20,
    model_label: str = "HCP 6L512",
) -> None:
    """各層の上位 Top-K 電極をガラス脳上にプロットし、各層の max r 電極を明示する"""
    single_layers = get_sorted_single_layers(layers)
    mni_all = roi_df[["mni_x", "mni_y", "mni_z"]].values.astype(np.float32)
    valid_mni = np.all(np.isfinite(mni_all), axis=1)

    n_panels = len(single_layers)
    fig, axes = plt.subplots(n_panels, 1, figsize=(11.0, 3.0 * n_panels))
    if n_panels == 1:
        axes = [axes]

    global_vmax = max(float(np.max(layers[l])) for l in single_layers)
    global_vmax = max(0.45, round(global_vmax + 0.02, 2))

    for ax, l_name in zip(axes, single_layers):
        r_vec = layers[l_name]
        valid_idx = np.where(valid_mni)[0]
        sorted_valid = valid_idx[np.argsort(r_vec[valid_idx])[::-1]]
        top_idx = sorted_valid[:top_k]
        best_idx = int(sorted_valid[0])
        best_row = roi_df.iloc[best_idx]
        lang_tag = get_language_area_tag(best_row["atlas_label"], best_row["roi"])

        coords = mni_all[top_idx]
        vals = r_vec[top_idx]
        # max r 電極を大きく強調
        sizes = np.full(len(top_idx), 34.0, dtype=np.float32)
        sizes[0] = 110.0

        title = (
            f"{model_label} [{l_name}] Top-{top_k} Nodes | "
            f"max r={r_vec[best_idx]:.3f} ({best_row['subject']}:{best_row['channel']}, "
            f"{best_row['atlas_label']} / {lang_tag})"
        )
        plotting.plot_markers(
            node_values=vals,
            node_coords=coords,
            node_size=sizes,
            node_cmap="hot_r",
            node_vmin=0.10,
            node_vmax=global_vmax,
            display_mode="lzr",
            colorbar=True,
            title=title,
            axes=ax,
        )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze_spatial_hierarchy(
    layers: Dict[str, np.ndarray],
    roi_df: pd.DataFrame,
    out_dir: str,
    model_label: str = "HCP 6L512",
) -> Dict:
    """
    各応答電極の『最良層（best layer: 1..L）』を求め、
    1) ガラス脳上に最良層を可視化
    2) ROI 階層（Early Aud=0 -> STG=1 -> MTG=2 -> IFG=3）および MNI 座標 (x, y, z) と
       最良層とのスピアマン相関を計算して構造的対応を定量化する
    """
    single_layers = get_sorted_single_layers(layers)
    n_layers = len(single_layers)
    R_mat = np.stack([layers[l] for l in single_layers], axis=0)  # (L, C)

    best_layer_idx = np.argmax(R_mat, axis=0) + 1  # 1..L
    best_layer_r = np.max(R_mat, axis=0)
    # 層重み付き重心（連続値としての代表層）
    pos_r = np.clip(R_mat, 0.0, None)
    layer_nums = np.arange(1, n_layers + 1, dtype=np.float32)[:, None]
    denom = np.sum(pos_r, axis=0) + 1e-8
    weighted_layer = np.sum(pos_r * layer_nums, axis=0) / denom

    df_sp = roi_df.copy()
    df_sp["best_layer"] = best_layer_idx
    df_sp["best_layer_r"] = best_layer_r
    df_sp["weighted_layer"] = weighted_layer
    df_sp["language_area"] = [
        get_language_area_tag(a, r) for a, r in zip(df_sp["atlas_label"], df_sp["roi"])
    ]
    df_sp.to_csv(os.path.join(out_dir, "electrode_best_layer_spatial.csv"), index=False)

    resp_mask = df_sp["is_responsive"].values.astype(bool)
    mni_all = df_sp[["mni_x", "mni_y", "mni_z"]].values.astype(np.float32)
    valid_resp = resp_mask & np.all(np.isfinite(mni_all), axis=1)

    # ROI 階層順とのスピアマン相関
    hier_map = {roi: i for i, roi in enumerate(ROI_HIERARCHY_ORDER)}
    hier_sub = df_sp[resp_mask & df_sp["roi"].isin(ROI_HIERARCHY_ORDER)].copy()
    hier_sub["roi_rank"] = hier_sub["roi"].map(hier_map)

    stats_out: Dict = {}
    if len(hier_sub) >= 5:
        rho_bl, p_bl = stats.spearmanr(hier_sub["roi_rank"], hier_sub["best_layer"])
        rho_wl, p_wl = stats.spearmanr(hier_sub["roi_rank"], hier_sub["weighted_layer"])
        stats_out["roi_hierarchy_vs_best_layer"] = {"spearman_rho": float(rho_bl), "p_value": float(p_bl), "n": int(len(hier_sub))}
        stats_out["roi_hierarchy_vs_weighted_layer"] = {"spearman_rho": float(rho_wl), "p_value": float(p_wl), "n": int(len(hier_sub))}

    # MNI 座標 (x: 左右, y: 前後[+が前頭], z: 上下) との相関（左半球応答電極 & 全応答電極）
    for scope_name, mask_s in [
        ("all_responsive", valid_resp),
        ("left_hemisphere_responsive", valid_resp & (mni_all[:, 0] < 0)),
    ]:
        if int(mask_s.sum()) >= 5:
            stats_out[scope_name] = {"n": int(mask_s.sum())}
            for ax_i, ax_name in enumerate(["mni_x", "mni_y", "mni_z"]):
                rho_b, p_b = stats.spearmanr(mni_all[mask_s, ax_i], best_layer_idx[mask_s])
                rho_w, p_w = stats.spearmanr(mni_all[mask_s, ax_i], weighted_layer[mask_s])
                stats_out[scope_name][f"{ax_name}_vs_best_layer"] = {"spearman_rho": float(rho_b), "p_value": float(p_b)}
                stats_out[scope_name][f"{ax_name}_vs_weighted_layer"] = {"spearman_rho": float(rho_w), "p_value": float(p_w)}

    # ROI ごとの最良層平均・中央値
    roi_summary = []
    for roi in ROI_HIERARCHY_ORDER + ["SM", "IPL", "Other"]:
        sub = df_sp[resp_mask & (df_sp["roi"] == roi)]
        if len(sub) == 0:
            continue
        roi_summary.append({
            "roi": roi,
            "display_name": ROI_DISPLAY_NAMES.get(roi, roi),
            "n_responsive": int(len(sub)),
            "mean_best_layer": float(sub["best_layer"].mean()),
            "median_best_layer": float(sub["best_layer"].median()),
            "mean_weighted_layer": float(sub["weighted_layer"].mean()),
            "mean_best_r": float(sub["best_layer_r"].mean()),
            "max_r_in_roi": float(sub["best_layer_r"].max()),
        })
    pd.DataFrame(roi_summary).to_csv(os.path.join(out_dir, "roi_best_layer_summary.csv"), index=False)

    # 可視化: 上段=最良層のガラス脳マップ、下段左=ROI別最良層、下段右=MNI Y座標(前後軸) vs 重み付き層
    fig = plt.figure(figsize=(12.0, 7.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.28)

    ax_brain = fig.add_subplot(gs[0, :])
    if int(valid_resp.sum()) >= 5:
        plotting.plot_markers(
            node_values=best_layer_idx[valid_resp].astype(np.float32),
            node_coords=mni_all[valid_resp],
            node_size=38,
            node_cmap="viridis",
            node_vmin=1.0,
            node_vmax=float(n_layers),
            display_mode="lzr",
            colorbar=True,
            title=f"{model_label}: Best Encoding Layer (1..{n_layers}) on Responsive Electrodes (N={int(valid_resp.sum())})",
            axes=ax_brain,
        )

    ax_roi = fig.add_subplot(gs[1, 0])
    rois_present = [r for r in ROI_HIERARCHY_ORDER if (resp_mask & (df_sp["roi"] == r)).any()]
    data_box = [df_sp.loc[resp_mask & (df_sp["roi"] == r), "weighted_layer"].values for r in rois_present]
    bp = ax_roi.boxplot(data_box, labels=[ROI_DISPLAY_NAMES[r] for r in rois_present], patch_artist=True)
    for patch, color in zip(bp["boxes"], ["#4C78A8", "#F58518", "#54A24B", "#E45756"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    ax_roi.set_ylabel("Layer Center of Mass (Weighted Layer)")
    rho_info = stats_out.get("roi_hierarchy_vs_weighted_layer", {})
    ax_roi.set_title(
        f"Cortical Hierarchy vs. SNN Layer\n"
        f"(Spearman rho={rho_info.get('spearman_rho', np.nan):.3f}, p={rho_info.get('p_value', np.nan):.2e})"
    )
    ax_roi.grid(axis="y", alpha=0.3)
    ax_roi.tick_params(axis="x", labelsize=8.5)

    ax_y = fig.add_subplot(gs[1, 1])
    lh_mask = valid_resp & (mni_all[:, 0] < 0)
    if int(lh_mask.sum()) >= 5:
        y_vals = mni_all[lh_mask, 1]
        wl_vals = weighted_layer[lh_mask]
        c_vals = best_layer_r[lh_mask]
        sc = ax_y.scatter(y_vals, wl_vals, c=c_vals, cmap="hot_r", s=26, alpha=0.85, edgecolors="k", linewidths=0.3)
        plt.colorbar(sc, ax=ax_y, label="Best Layer r")
        # 線形トレンド線
        slope, intercept = np.polyfit(y_vals, wl_vals, 1)
        xs = np.linspace(y_vals.min(), y_vals.max(), 100)
        ax_y.plot(xs, slope * xs + intercept, color="#222222", linestyle="--", linewidth=1.2)
        y_info = stats_out["left_hemisphere_responsive"]["mni_y_vs_weighted_layer"]
        ax_y.set_title(
            f"Left Hemisphere Posterior->Anterior (MNI Y) vs. SNN Layer\n"
            f"(Spearman rho={y_info['spearman_rho']:.3f}, p={y_info['p_value']:.2e})"
        )
        ax_y.set_xlabel("MNI Y [mm] (Posterior <---> Anterior)")
        ax_y.set_ylabel("Layer Center of Mass (Weighted Layer)")
        ax_y.grid(alpha=0.3)

    fig.savefig(os.path.join(out_dir, "fig_layer_spatial_hierarchy.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return stats_out


# =============================================================================
# 3. 解析 B: 単一 SNN ニューロン × 単一 ECoG 電極の 1対1 直接相関解析
# =============================================================================
@torch.no_grad()
def compute_one_to_one_correlations_gpu(
    h5_path: str,
    Y_ecog: np.ndarray,
    lag_offsets: List[int],
    lags_ms: List[float],
    alif_counts: List[int],
    device: str = "cuda",
) -> Dict[str, np.ndarray]:
    """
    全単一 SNN ニューロン (sum_l D_l) × 全 ECoG 電極 (C) のラグ付きピアソン相関係数を
    GPU 上で一括計算し、各ペアの最適ラグでの最大符号付き相関・最大絶対相関を返す。

    ラグ定義 (run_ridge_encoding.py と統一):
      offset > 0: 過去の SNN 活動 X[t - offset] と現在の脳活動 Y[t] の相関
    """
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    T, C = Y_ecog.shape
    max_abs_off = max(abs(o) for o in lag_offsets)

    # 有効時間区間 [t_start, t_end) を全ラグで統一して厳密比較
    t_start = max_abs_off
    t_end = T - max_abs_off
    T_eff = t_end - t_start

    # ECoG を Z-score 正規化 (T_eff, C)
    Y_seg = torch.from_numpy(Y_ecog[t_start:t_end]).to(dev, dtype=torch.float32)
    Y_seg = Y_seg - Y_seg.mean(dim=0, keepdim=True)
    Y_std = Y_seg.std(dim=0, keepdim=True).clamp(min=1e-8)
    Y_norm = Y_seg / Y_std  # (T_eff, C)

    layer_names: List[str] = []
    neuron_layer_ids: List[int] = []
    neuron_local_ids: List[int] = []
    neuron_types: List[str] = []

    best_r_signed_all: List[np.ndarray] = []
    best_r_abs_all: List[np.ndarray] = []
    best_lag_idx_all: List[np.ndarray] = []
    best_r_pos_all: List[np.ndarray] = []

    with h5py.File(h5_path, "r") as f:
        keys = sorted(
            [k for k in f.keys() if re.fullmatch(r"layer_\d+", k) and int(k.split("_")[1]) >= 1],
            key=lambda x: int(x.split("_")[1]),
        )
        for l_idx, k in enumerate(keys):
            X_full = f[k][:].astype(np.float32)  # (T, D)
            D = X_full.shape[1]
            n_alif = alif_counts[l_idx] if l_idx < len(alif_counts) else D // 2

            layer_names.append(k)
            neuron_layer_ids.extend([l_idx + 1] * D)
            neuron_local_ids.extend(list(range(D)))
            neuron_types.extend(["ALIF" if u < n_alif else "LIF" for u in range(D)])

            X_gpu = torch.from_numpy(X_full).to(dev, dtype=torch.float32)

            # (D, C) のトラッキング用テンソル
            max_abs = torch.full((D, C), -1.0, device=dev, dtype=torch.float32)
            best_signed = torch.zeros((D, C), device=dev, dtype=torch.float32)
            best_lag = torch.zeros((D, C), device=dev, dtype=torch.int32)
            max_pos = torch.full((D, C), -2.0, device=dev, dtype=torch.float32)

            for li, off in enumerate(lag_offsets):
                # X[t - off] vs Y[t]
                x_s = t_start - off
                x_e = t_end - off
                X_seg = X_gpu[x_s:x_e]  # (T_eff, D)
                X_seg = X_seg - X_seg.mean(dim=0, keepdim=True)
                X_std = X_seg.std(dim=0, keepdim=True)
                valid_u = (X_std > 1e-8).squeeze(0)  # 定数ニューロン対策
                X_norm = torch.zeros_like(X_seg)
                X_norm[:, valid_u] = X_seg[:, valid_u] / X_std[:, valid_u]

                # Pearson r matrix: (D, C)
                R = (X_norm.T @ Y_norm) / float(T_eff)
                R = torch.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
                R_abs = R.abs()

                better = R_abs > max_abs
                max_abs = torch.where(better, R_abs, max_abs)
                best_signed = torch.where(better, R, best_signed)
                best_lag = torch.where(better, torch.full_like(best_lag, li), best_lag)
                max_pos = torch.maximum(max_pos, R)

            best_r_signed_all.append(best_signed.cpu().numpy())
            best_r_abs_all.append(max_abs.cpu().numpy())
            best_lag_idx_all.append(best_lag.cpu().numpy())
            best_r_pos_all.append(max_pos.cpu().numpy())

            del X_gpu, max_abs, best_signed, best_lag, max_pos
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    return {
        "layer_names": np.asarray(layer_names),
        "neuron_layer_id": np.asarray(neuron_layer_ids, dtype=np.int32),
        "neuron_local_id": np.asarray(neuron_local_ids, dtype=np.int32),
        "neuron_type": np.asarray(neuron_types),
        "lags_ms": np.asarray(lags_ms, dtype=np.float32),
        "best_r_signed": np.concatenate(best_r_signed_all, axis=0),  # (N_total, C)
        "best_r_abs": np.concatenate(best_r_abs_all, axis=0),        # (N_total, C)
        "best_r_pos": np.concatenate(best_r_pos_all, axis=0),        # (N_total, C)
        "best_lag_idx": np.concatenate(best_lag_idx_all, axis=0),    # (N_total, C)
    }


def summarize_and_plot_one_to_one(
    corr_tr: Dict[str, np.ndarray],
    corr_unt: Optional[Dict[str, np.ndarray]],
    layers_ridge: Dict[str, np.ndarray],
    roi_df: pd.DataFrame,
    out_dir: str,
    model_label: str = "HCP 6L512",
) -> Dict:
    """1対1直接相関のCSVテーブル出力・統計サマリー・4パネル図を作成"""
    R_abs = corr_tr["best_r_abs"]        # (N_neurons, C)
    R_signed = corr_tr["best_r_signed"]  # (N_neurons, C)
    Lag_idx = corr_tr["best_lag_idx"]    # (N_neurons, C)
    lags_ms = corr_tr["lags_ms"]
    n_layer_id = corr_tr["neuron_layer_id"]
    n_local_id = corr_tr["neuron_local_id"]
    n_type = corr_tr["neuron_type"]
    n_layers = int(n_layer_id.max())
    N_neurons, C = R_abs.shape

    resp_mask = roi_df["is_responsive"].values.astype(bool)
    ridge_all = layers_ridge.get("layer_all", layers_ridge[get_sorted_single_layers(layers_ridge)[-1]])

    # 1) 各電極（ノード）に対する最良の単一 SNN ニューロン
    best_u_per_e = np.argmax(R_abs, axis=0)  # (C,)
    e_rows = []
    for c in range(C):
        u = int(best_u_per_e[c])
        row = roi_df.iloc[c]
        e_rows.append({
            "electrode_idx": c,
            "subject": str(row["subject"]),
            "channel": str(row["channel"]),
            "roi": str(row["roi"]),
            "atlas_label": str(row["atlas_label"]),
            "language_area": get_language_area_tag(row["atlas_label"], row["roi"]),
            "is_responsive": bool(row["is_responsive"]),
            "mni_x": float(row["mni_x"]),
            "mni_y": float(row["mni_y"]),
            "mni_z": float(row["mni_z"]),
            "ridge_all_r": float(ridge_all[c]),
            "one2one_max_abs_r": float(R_abs[u, c]),
            "one2one_signed_r": float(R_signed[u, c]),
            "one2one_best_lag_ms": float(lags_ms[Lag_idx[u, c]]),
            "best_neuron_global_idx": u,
            "best_neuron_layer": int(n_layer_id[u]),
            "best_neuron_local_idx": int(n_local_id[u]),
            "best_neuron_type": str(n_type[u]),
        })
    df_e = pd.DataFrame(e_rows)
    if corr_unt is not None:
        unt_best_e = np.max(corr_unt["best_r_abs"], axis=0)
        df_e["untrained_one2one_max_abs_r"] = unt_best_e
        df_e["delta_trained_minus_untrained"] = df_e["one2one_max_abs_r"] - df_e["untrained_one2one_max_abs_r"]
    df_e.sort_values("one2one_max_abs_r", ascending=False).to_csv(
        os.path.join(out_dir, "one_to_one_best_neuron_per_electrode.csv"), index=False
    )

    # 2) 各単一 SNN ニューロンに対する最良の ECoG 電極（ノード）
    best_e_per_u = np.argmax(R_abs, axis=1)  # (N_neurons,)
    u_rows = []
    for u in range(N_neurons):
        c = int(best_e_per_u[u])
        row = roi_df.iloc[c]
        u_rows.append({
            "neuron_global_idx": u,
            "layer": int(n_layer_id[u]),
            "neuron_local_idx": int(n_local_id[u]),
            "neuron_type": str(n_type[u]),
            "one2one_max_abs_r": float(R_abs[u, c]),
            "one2one_signed_r": float(R_signed[u, c]),
            "one2one_best_lag_ms": float(lags_ms[Lag_idx[u, c]]),
            "best_electrode_idx": c,
            "subject": str(row["subject"]),
            "channel": str(row["channel"]),
            "roi": str(row["roi"]),
            "atlas_label": str(row["atlas_label"]),
            "language_area": get_language_area_tag(row["atlas_label"], row["roi"]),
            "is_responsive": bool(row["is_responsive"]),
        })
    df_u = pd.DataFrame(u_rows)
    df_u.sort_values("one2one_max_abs_r", ascending=False).to_csv(
        os.path.join(out_dir, "one_to_one_best_electrode_per_neuron.csv"), index=False
    )

    # 3) 層別 × ROI 別の 1対1 最大相関サマリー & ALIF vs LIF 比較
    summary_rows = []
    roi_layer_mat = np.zeros((len(ROI_HIERARCHY_ORDER), n_layers), dtype=np.float32)

    for r_i, roi in enumerate(ROI_HIERARCHY_ORDER):
        e_mask = resp_mask & (roi_df["roi"].values == roi)
        if not e_mask.any():
            continue
        for l_num in range(1, n_layers + 1):
            u_mask = n_layer_id == l_num
            # 各電極について、その層内で最も高い 1対1 |r|
            per_e_layer_max = np.max(R_abs[np.ix_(u_mask, e_mask)], axis=0)
            roi_layer_mat[r_i, l_num - 1] = float(per_e_layer_max.mean())
            summary_rows.append({
                "roi": roi,
                "layer": f"layer_{l_num:02d}",
                "n_electrodes": int(e_mask.sum()),
                "mean_one2one_max_abs_r": float(per_e_layer_max.mean()),
                "max_one2one_abs_r": float(per_e_layer_max.max()),
            })

    pd.DataFrame(summary_rows).to_csv(os.path.join(out_dir, "one_to_one_roi_layer_summary.csv"), index=False)

    # ALIF vs LIF 比較（各ニューロンの最良応答電極との相関）
    alif_vals = df_u.loc[df_u["neuron_type"] == "ALIF", "one2one_max_abs_r"].values
    lif_vals = df_u.loc[df_u["neuron_type"] == "LIF", "one2one_max_abs_r"].values
    u_stat, p_alif_lif = stats.mannwhitneyu(alif_vals, lif_vals, alternative="two-sided")

    # 応答電極における Trained vs Untrained の 1対1 比較
    meta_1to1: Dict = {
        "n_neurons": int(N_neurons),
        "n_electrodes": int(C),
        "n_responsive_electrodes": int(resp_mask.sum()),
        "overall_max_one2one_abs_r": float(df_e["one2one_max_abs_r"].max()),
        "top_pair": df_e.sort_values("one2one_max_abs_r", ascending=False).iloc[0].to_dict(),
        "responsive_mean_one2one_abs_r": float(df_e.loc[resp_mask, "one2one_max_abs_r"].mean()),
        "responsive_median_one2one_abs_r": float(df_e.loc[resp_mask, "one2one_max_abs_r"].median()),
        "ridge_vs_one2one_spearman_on_responsive": {
            "rho": float(stats.spearmanr(df_e.loc[resp_mask, "ridge_all_r"], df_e.loc[resp_mask, "one2one_max_abs_r"])[0]),
            "p_value": float(stats.spearmanr(df_e.loc[resp_mask, "ridge_all_r"], df_e.loc[resp_mask, "one2one_max_abs_r"])[1]),
        },
        "alif_vs_lif_neuron_max_abs_r": {
            "alif_mean": float(alif_vals.mean()),
            "alif_median": float(np.median(alif_vals)),
            "alif_max": float(alif_vals.max()),
            "lif_mean": float(lif_vals.mean()),
            "lif_median": float(np.median(lif_vals)),
            "lif_max": float(lif_vals.max()),
            "mannwhitney_u": float(u_stat),
            "p_value": float(p_alif_lif),
        },
    }
    if corr_unt is not None:
        tr_resp = df_e.loc[resp_mask, "one2one_max_abs_r"].values
        unt_resp = df_e.loc[resp_mask, "untrained_one2one_max_abs_r"].values
        w_stat, p_tu = stats.wilcoxon(tr_resp, unt_resp)
        meta_1to1["trained_vs_untrained_one2one_responsive"] = {
            "trained_mean": float(tr_resp.mean()),
            "untrained_mean": float(unt_resp.mean()),
            "delta_mean": float((tr_resp - unt_resp).mean()),
            "win_rate": float(np.mean(tr_resp > unt_resp)),
            "wilcoxon_p": float(p_tu),
        }

    # 4) 4パネル可視化図
    fig = plt.figure(figsize=(13.0, 9.5))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.28)

    # (a) ROI x Layer ヒートマップ
    ax1 = fig.add_subplot(gs[0, 0])
    im = ax1.imshow(roi_layer_mat, aspect="auto", cmap="YlOrRd")
    ax1.set_xticks(range(n_layers))
    ax1.set_xticklabels([f"L{i+1}" for i in range(n_layers)])
    ax1.set_yticks(range(len(ROI_HIERARCHY_ORDER)))
    ax1.set_yticklabels([ROI_DISPLAY_NAMES[r] for r in ROI_HIERARCHY_ORDER])
    for i in range(len(ROI_HIERARCHY_ORDER)):
        for j in range(n_layers):
            ax1.text(j, i, f"{roi_layer_mat[i, j]:.3f}", ha="center", va="center", fontsize=8.5, color="black")
    plt.colorbar(im, ax=ax1, label="Mean 1-to-1 max |r|")
    ax1.set_title("(a) 1-to-1 Direct Correlation by ROI & Layer")

    # (b) Ridge 多変量 r vs 単一ニューロン 1対1 max |r|
    ax2 = fig.add_subplot(gs[0, 1])
    roi_colors = {"Early_Auditory": "#4C78A8", "STG": "#F58518", "MTG": "#54A24B", "IFG": "#E45756"}
    for roi in ROI_HIERARCHY_ORDER:
        sub = df_e[resp_mask & (df_e["roi"] == roi)]
        ax2.scatter(sub["ridge_all_r"], sub["one2one_max_abs_r"], label=ROI_DISPLAY_NAMES[roi],
                    s=26, alpha=0.8, color=roi_colors[roi], edgecolors="k", linewidths=0.25)
    other_sub = df_e[resp_mask & (~df_e["roi"].isin(ROI_HIERARCHY_ORDER))]
    if len(other_sub) > 0:
        ax2.scatter(other_sub["ridge_all_r"], other_sub["one2one_max_abs_r"], label="Other Resp.",
                    s=18, alpha=0.45, color="#888888")
    lim_max = max(float(df_e.loc[resp_mask, "ridge_all_r"].max()), float(df_e.loc[resp_mask, "one2one_max_abs_r"].max())) + 0.03
    ax2.plot([0, lim_max], [0, lim_max], linestyle="--", color="gray", linewidth=1.0)
    rho_rv1 = meta_1to1["ridge_vs_one2one_spearman_on_responsive"]["rho"]
    ax2.set_xlabel("Multivariate Ridge Encoding r (all layers)")
    ax2.set_ylabel("Single-Neuron 1-to-1 max |r|")
    ax2.set_title(f"(b) Ridge vs. 1-to-1 Single-Neuron Correlation (rho={rho_rv1:.3f})")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(alpha=0.3)

    # (c) 層別 ALIF vs LIF の 1対1 相関比較
    ax3 = fig.add_subplot(gs[1, 0])
    x_pos = np.arange(n_layers)
    alif_means = [df_u[(df_u["layer"] == l) & (df_u["neuron_type"] == "ALIF")]["one2one_max_abs_r"].mean() for l in range(1, n_layers + 1)]
    lif_means = [df_u[(df_u["layer"] == l) & (df_u["neuron_type"] == "LIF")]["one2one_max_abs_r"].mean() for l in range(1, n_layers + 1)]
    w = 0.36
    ax3.bar(x_pos - w / 2, alif_means, width=w, label="ALIF", color="#E45756", alpha=0.85)
    ax3.bar(x_pos + w / 2, lif_means, width=w, label="LIF", color="#4C78A8", alpha=0.85)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"L{i+1}" for i in range(n_layers)])
    ax3.set_ylabel("Mean Neuron Best 1-to-1 |r|")
    ax3.set_title(f"(c) Single-Neuron 1-to-1 |r|: ALIF vs. LIF (p={p_alif_lif:.2e})")
    ax3.legend(fontsize=8.5)
    ax3.grid(axis="y", alpha=0.3)

    # (d) 1対1 相関のガラス脳マップ（応答電極）
    ax4 = fig.add_subplot(gs[1, 1])
    mni_all = df_e[["mni_x", "mni_y", "mni_z"]].values.astype(np.float32)
    valid_resp = resp_mask & np.all(np.isfinite(mni_all), axis=1)
    if int(valid_resp.sum()) >= 5:
        vals_1to1 = df_e["one2one_max_abs_r"].values[valid_resp]
        plotting.plot_markers(
            node_values=vals_1to1,
            node_coords=mni_all[valid_resp],
            node_size=30,
            node_cmap="hot_r",
            node_vmin=0.05,
            node_vmax=max(0.25, float(vals_1to1.max())),
            display_mode="lzr",
            colorbar=True,
            title=f"(d) 1-to-1 Max |r| Brain Map ({model_label})",
            axes=ax4,
        )

    fig.savefig(os.path.join(out_dir, "fig_one_to_one_correspondence.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return meta_1to1


# =============================================================================
# 4. メイン処理
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Per-layer max-r electrode localization, top-node visualization, and 1-to-1 neuron-electrode correlation."
    )
    parser.add_argument("--npz", type=str, required=True, help="Path to encoding_r_per_electrode.npz")
    parser.add_argument("--roi_csv", type=str, required=True, help="Path to electrode_roi_assignments.csv from analyze_phase1_roi.py")
    parser.add_argument("--ecog_dir", type=str, required=True, help="Path to podcast_ecog_50hz directory")
    parser.add_argument("--hcp_h5", type=str, required=True, help="Path to Trained HCP 50 Hz HDF5 file")
    parser.add_argument("--untrained_h5", type=str, default="", help="Optional path to Untrained HCP 50 Hz HDF5 file")
    parser.add_argument("--config_json", type=str, default="", help="Optional path to HCP run config.json (for exact ALIF counts)")
    parser.add_argument("--hcp_model", type=str, default="hcp_6L512_libri_10h_stable", help="HCP model key in NPZ")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--top_k", type=int, default=20, help="Number of top electrodes to save and plot per layer")
    parser.add_argument("--lag_min_ms", type=float, default=-500.0, help="Min lag in ms (default: -500.0)")
    parser.add_argument("--lag_max_ms", type=float, default=500.0, help="Max lag in ms (default: +500.0)")
    parser.add_argument("--lag_step_ms", type=float, default=100.0, help="Lag step in ms (default: 100.0)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("=== [1/4] Loading Ridge encoding results & ROI assignments ===")
    layers, npz_subs, npz_names, _ = load_hcp_layers_from_npz(args.npz, args.hcp_model)
    roi_df = pd.read_csv(args.roi_csv)
    if len(roi_df) != len(npz_subs):
        raise ValueError(f"Electrode count mismatch: roi_csv={len(roi_df)} vs npz={len(npz_subs)}")
    if not (np.array_equal(roi_df["subject"].astype(str).values, npz_subs) and
            np.array_equal(roi_df["channel"].astype(str).values, npz_names)):
        raise ValueError("Electrode ordering mismatch between roi_csv and npz.")

    print("=== [2/4] Identifying per-layer max-r electrodes & Top-K brain maps ===")
    df_max, _ = analyze_per_layer_max_and_top_nodes(layers, roi_df, args.out_dir, top_k=args.top_k)
    print(df_max[["layer", "max_r", "subject", "channel", "atlas_label", "language_area"]].to_string(index=False))

    plot_top_nodes_per_layer_brainmap(
        layers=layers,
        roi_df=roi_df,
        out_path=os.path.join(args.out_dir, "fig_top_nodes_by_layer_brainmap.png"),
        top_k=args.top_k,
        model_label=args.hcp_model,
    )
    spatial_stats = analyze_spatial_hierarchy(
        layers=layers,
        roi_df=roi_df,
        out_dir=args.out_dir,
        model_label=args.hcp_model,
    )

    print("\n=== [3/4] Loading 50 Hz ECoG & computing 1-to-1 Neuron-to-Node correlations ===")
    Y_ecog, ecog_subs, ecog_names, _ = load_all_subjects_ecog(args.ecog_dir)
    if not (np.array_equal(np.asarray(ecog_subs), npz_subs) and
            np.array_equal(np.asarray(ecog_names), npz_names)):
        raise ValueError("Electrode ordering mismatch between ecog_dir and npz.")

    with h5py.File(args.hcp_h5, "r") as f:
        h5_layer_keys = sorted(
            [k for k in f.keys() if re.fullmatch(r"layer_\d+", k) and int(k.split("_")[1]) >= 1],
            key=lambda x: int(x.split("_")[1]),
        )
        layer_sizes = [int(f[k].shape[1]) for k in h5_layer_keys]

    alif_counts = get_alif_counts(len(h5_layer_keys), layer_sizes, args.config_json or None)
    lag_offsets, lags_ms = make_lag_offsets(args.lag_min_ms, args.lag_max_ms, args.lag_step_ms, sfreq_hz=50.0)
    print(f"  Layers={len(h5_layer_keys)}, Sizes={layer_sizes}, ALIF counts={alif_counts}")
    print(f"  Lags ({len(lags_ms)}): {lags_ms} ms")

    corr_tr = compute_one_to_one_correlations_gpu(
        h5_path=args.hcp_h5,
        Y_ecog=Y_ecog,
        lag_offsets=lag_offsets,
        lags_ms=lags_ms,
        alif_counts=alif_counts,
        device=args.device,
    )

    corr_unt = None
    if args.untrained_h5 and os.path.isfile(args.untrained_h5):
        print("  Also computing 1-to-1 correlations for Untrained HCP baseline...")
        corr_unt = compute_one_to_one_correlations_gpu(
            h5_path=args.untrained_h5,
            Y_ecog=Y_ecog,
            lag_offsets=lag_offsets,
            lags_ms=lags_ms,
            alif_counts=alif_counts,
            device=args.device,
        )

    print("=== [4/4] Saving 1-to-1 summaries & figures ===")
    meta_1to1 = summarize_and_plot_one_to_one(
        corr_tr=corr_tr,
        corr_unt=corr_unt,
        layers_ridge=layers,
        roi_df=roi_df,
        out_dir=args.out_dir,
        model_label=args.hcp_model,
    )

    summary_json = {
        "hcp_model": args.hcp_model,
        "elapsed_sec": float(time.time() - t0),
        "spatial_hierarchy_stats": spatial_stats,
        "one_to_one_stats": meta_1to1,
    }
    summary_path = os.path.join(args.out_dir, "correspondence_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    print(f"\n[Done in {time.time() - t0:.1f}s] Results saved to: {os.path.abspath(args.out_dir)}")
    print(f"  Overall max 1-to-1 |r|: {meta_1to1['overall_max_one2one_abs_r']:.4f}")
    tp = meta_1to1["top_pair"]
    print(
        f"  Top 1-to-1 pair: L{tp['best_neuron_layer']}-unit{tp['best_neuron_local_idx']} ({tp['best_neuron_type']}) "
        f"<-> {tp['subject']}:{tp['channel']} ({tp['atlas_label']} / {tp['language_area']}) "
        f"| signed r={tp['one2one_signed_r']:.4f}, lag={tp['one2one_best_lag_ms']:.0f} ms"
    )
    if "trained_vs_untrained_one2one_responsive" in meta_1to1:
        tu = meta_1to1["trained_vs_untrained_one2one_responsive"]
        print(
            f"  Trained vs Untrained 1-to-1 (responsive): "
            f"{tu['trained_mean']:.4f} vs {tu['untrained_mean']:.4f} "
            f"(win_rate={tu['win_rate']*100:.1f}%, p={tu['wilcoxon_p']:.2e})"
        )


if __name__ == "__main__":
    main()
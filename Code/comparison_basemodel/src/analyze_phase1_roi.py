#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 1 Post-Hoc ROI Analysis & Visualization for The "Podcast" ECoG Encoding Results.

Uses MNI152 electrode coordinates and nilearn's AAL (or Harvard-Oxford) Cortical Atlas to:
  1. Assign all 1,268 electrodes to anatomical ROIs (Early Auditory [Heschl], STG, MTG, IFG, SM, IPL, Other)
     with cortical-surface nearest-voxel lookup (for subdural ECoG electrodes slightly outside gray matter mask).
  2. Compare all models & layers per ROI, both across all electrodes and across an unbiased
     "auditory-responsive union" electrode set (electrodes with r > threshold in ANY model).
  3. Run paired Wilcoxon signed-rank tests with Benjamini-Hochberg FDR correction across key model pairs
     (e.g., HCP vs Untrained, HCP vs fbank, HCP L3 vs L1, HCP vs SSL baselines).
  4. Generate publication-ready figures:
       - fig1_layer_profiles_by_roi.png    (layer depth profiles across ROIs)
       - fig2_roi_model_comparison_bar.png (best-layer comparison bar plots per ROI)
       - fig3_hcp_advantage_scatter.png    (electrode-wise scatter: HCP vs Untrained & HCP vs fbank)
       - fig4_brain_maps.png               (glass brain maps of r and delta-r via nilearn)

Usage:
    python3 analyze_phase1_roi.py \
        --npz /path/to/results/phase1_ridge/encoding_r_per_electrode.npz \
        --out_dir /path/to/results/phase1_roi_analysis \
        --atlas_source aal
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import datasets, plotting
from scipy import stats
from statsmodels.stats.multitest import multipletests


# =============================================================================
# 1. Atlas (AAL / Harvard-Oxford) -> 聴覚・言語 ROI マッピング
# =============================================================================
ROI_ORDER = [
    "Early_Auditory",  # AAL: Heschl_L/R | HO: Heschl's Gyrus, Planum Temporale, Planum Polare
    "STG",             # AAL: Temporal_Sup / Temporal_Pole_Sup | HO: Superior Temporal Gyrus
    "MTG",             # AAL: Temporal_Mid / Temporal_Pole_Mid | HO: Middle Temporal Gyrus
    "IFG",             # AAL: Frontal_Inf_Oper/Tri/Orb | HO: Inferior Frontal Gyrus
    "SM",              # AAL: Precentral / Postcentral / Rolandic_Oper | HO: Pre/Postcentral
    "IPL",             # AAL: SupraMarginal / Angular | HO: Supramarginal / Angular Gyrus
    "Other",           # Non-auditory / Other cortical regions
]

ROI_DISPLAY = {
    "Early_Auditory": "Early Auditory\n(Heschl / A1)",
    "STG": "STG\n(Superior Temp.)",
    "MTG": "MTG",
    "IFG": "IFG\n(Broca)",
    "SM": "Sensorimotor\n(Pre/PostCG)",
    "IPL": "IPL\n(SMG / AG)",
    "Other": "Other\n(Control)",
}


def map_aal_label_to_roi(label: str) -> str:
    low = label.lower()
    if low.startswith("heschl"):
        return "Early_Auditory"
    if low.startswith("temporal_sup") or low.startswith("temporal_pole_sup"):
        return "STG"
    if low.startswith("temporal_mid") or low.startswith("temporal_pole_mid"):
        return "MTG"
    if low.startswith("frontal_inf_"):
        return "IFG"
    if low.startswith("precentral") or low.startswith("postcentral") or low.startswith("rolandic_oper"):
        return "SM"
    if low.startswith("supramarginal") or low.startswith("angular"):
        return "IPL"
    return "Other"


def map_ho_label_to_roi(label: str) -> str:
    low = label.lower()
    if any(k in low for k in ("heschl", "planum temporale", "planum polare")):
        return "Early_Auditory"
    if "superior temporal gyrus" in low:
        return "STG"
    if "middle temporal gyrus" in low:
        return "MTG"
    if "inferior frontal gyrus" in low or "frontal operculum" in low:
        return "IFG"
    if any(k in low for k in ("precentral gyrus", "postcentral gyrus", "central opercular", "subcentral")):
        return "SM"
    if any(k in low for k in ("supramarginal gyrus", "angular gyrus")):
        return "IPL"
    return "Other"


def load_atlas_volume_and_map(
    atlas_source: str = "aal",
    ho_atlas_name: str = "cort-maxprob-thr25-2mm",
) -> Tuple[str, nib.Nifti1Image, Dict[int, str], Any]:
    """
    指定アトラス (aal / harvard_oxford / auto) を読み込み、
    (used_source, nib_img, voxel_id_to_label_dict, label_to_roi_fn) を返す。
    """
    source = atlas_source.lower()

    if source in ("harvard_oxford", "auto"):
        try:
            print(f"  Fetching Harvard-Oxford atlas: {ho_atlas_name} ...")
            atlas = datasets.fetch_atlas_harvard_oxford(ho_atlas_name)
            atlas_img = atlas.maps if isinstance(atlas.maps, nib.Nifti1Image) else nib.load(atlas.maps)
            id_to_label = {idx: str(lbl) for idx, lbl in enumerate(atlas.labels) if idx > 0}
            return "harvard_oxford", atlas_img, id_to_label, map_ho_label_to_roi
        except Exception as exc:
            if source == "harvard_oxford":
                raise
            print(f"  [WARN] Harvard-Oxford fetch failed ({exc}); falling back to AAL atlas.")

    print("  Loading AAL atlas (SPM12) ...")
    atlas = datasets.fetch_atlas_aal()
    atlas_img = atlas.maps if isinstance(atlas.maps, nib.Nifti1Image) else nib.load(atlas.maps)
    # AAL はボクセル値が atlas.indices の整数値 (例: 8101, 8111) に対応
    id_to_label = {int(idx_str): str(lbl) for idx_str, lbl in zip(atlas.indices, atlas.labels)}
    return "aal", atlas_img, id_to_label, map_aal_label_to_roi


def assign_anatomical_rois(
    mni_coords: np.ndarray,
    atlas_source: str = "aal",
    ho_atlas_name: str = "cort-maxprob-thr25-2mm",
    search_radius_mm: float = 8.0,
) -> Tuple[str, List[str], List[str], np.ndarray, np.ndarray]:
    """
    MNI152 座標 (C, 3) を解剖学的アトラスに照合する。
    硬膜下 ECoG 電極は皮質表面に接しているため、直下のボクセルが Background (0) の場合は
    search_radius_mm 以内の最近傍非ゼロ皮質ボクセルを探索して割り当てる。
    """
    coords = mni_coords.astype(np.float64).copy()
    valid_mask = np.all(np.isfinite(coords), axis=1)

    # 単位がメートル (|coord| < 1.0) の場合は自動で mm に変換
    if np.any(valid_mask):
        max_abs = float(np.nanmax(np.abs(coords[valid_mask])))
        if max_abs < 1.0:
            print(f"  [INFO] Detected MNI coordinates in meters (max={max_abs:.4f}); converting to mm (*1000).")
            coords *= 1000.0

    used_source, atlas_img, id_to_label, map_fn = load_atlas_volume_and_map(
        atlas_source=atlas_source,
        ho_atlas_name=ho_atlas_name,
    )
    atlas_data = np.asarray(atlas_img.dataobj)
    if atlas_data.ndim == 4:
        atlas_data = atlas_data[..., 0]
    affine = atlas_img.affine
    inv_affine = np.linalg.inv(affine)
    voxel_sizes = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))

    # 探索半径内のオフセットを距離昇順で事前計算
    max_vox = np.ceil(search_radius_mm / voxel_sizes).astype(int)
    grid = np.mgrid[
        -max_vox[0] : max_vox[0] + 1,
        -max_vox[1] : max_vox[1] + 1,
        -max_vox[2] : max_vox[2] + 1,
    ].reshape(3, -1).T
    dists_mm = np.sqrt(((grid * voxel_sizes[None, :]) ** 2).sum(axis=1))
    keep = dists_mm <= search_radius_mm
    offsets = grid[keep]
    offset_dists = dists_mm[keep]
    order = np.argsort(offset_dists)
    offsets = offsets[order]
    offset_dists = offset_dists[order]

    shape = np.array(atlas_data.shape[:3], dtype=int)
    atlas_labels: List[str] = []
    roi_groups: List[str] = []
    snap_dists: List[float] = []

    for i in range(len(coords)):
        if not valid_mask[i]:
            atlas_labels.append("Unknown (NaN)")
            roi_groups.append("Other")
            snap_dists.append(np.nan)
            continue

        vox = np.round(nib.affines.apply_affine(inv_affine, coords[i])).astype(int)
        found_lbl = "Background"
        found_dist = np.nan

        for off, d_mm in zip(offsets, offset_dists):
            cand = vox + off
            if np.all(cand >= 0) and np.all(cand < shape):
                val = int(round(float(atlas_data[cand[0], cand[1], cand[2]])))
                if val in id_to_label:
                    found_lbl = id_to_label[val]
                    found_dist = float(d_mm)
                    break

        atlas_labels.append(found_lbl)
        roi_groups.append(map_fn(found_lbl) if found_lbl != "Background" else "Other")
        snap_dists.append(found_dist)

    return used_source, atlas_labels, roi_groups, np.asarray(snap_dists, dtype=np.float32), coords.astype(np.float32)


# =============================================================================
# 2. モデル・層パース＆集計ユーティリティ
# =============================================================================
def parse_npz_models(npz_data) -> Dict[str, Dict[str, np.ndarray]]:
    """encoding_r_per_electrode.npz から {model: {layer: r_array}} を構築する"""
    models: Dict[str, Dict[str, np.ndarray]] = {}
    for key in npz_data.files:
        if "__" not in key:
            continue
        model, layer = key.split("__", 1)
        models.setdefault(model, {})[layer] = npz_data[key].astype(np.float32)
    return models


def layer_sort_key(lname: str) -> Tuple[int, int, str]:
    if lname == "layer_all":
        return (1, 999, lname)
    if lname.startswith("layer_"):
        tok = lname.split("_", 1)[1]
        if tok.isdigit():
            return (0, int(tok), lname)
    return (2, 0, lname)


def get_numeric_layers(layer_dict: Dict[str, np.ndarray]) -> List[str]:
    return sorted(
        [l for l in layer_dict.keys() if l != "layer_all"],
        key=layer_sort_key,
    )


def pick_best_layer_per_model(
    models: Dict[str, Dict[str, np.ndarray]],
    mask: np.ndarray,
    prefer_all_for_hcp: bool = False,
) -> Dict[str, Tuple[str, np.ndarray]]:
    """指定マスク上で平均 r が最大の層を各モデルから選ぶ"""
    best: Dict[str, Tuple[str, np.ndarray]] = {}
    for m, ldict in models.items():
        if prefer_all_for_hcp and "layer_all" in ldict:
            best[m] = ("layer_all", ldict["layer_all"])
            continue
        best_l = None
        best_val = -1e9
        for l in sorted(ldict.keys(), key=layer_sort_key):
            val = float(ldict[l][mask].mean()) if np.any(mask) else float(ldict[l].mean())
            if val > best_val:
                best_val = val
                best_l = l
        assert best_l is not None
        best[m] = (best_l, ldict[best_l])
    return best


def run_paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    """対応あり Wilcoxon 符号付順位検定。戻り値: (mean_diff, median_diff, p_value)"""
    diff = a - b
    mean_diff = float(np.mean(diff))
    med_diff = float(np.median(diff))
    if len(diff) < 5 or np.allclose(diff, 0.0):
        return mean_diff, med_diff, 1.0
    try:
        res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        pval = float(res.pvalue)
    except ValueError:
        pval = 1.0
    return mean_diff, med_diff, pval


# =============================================================================
# 3. 可視化関数
# =============================================================================
MODEL_COLORS = {
    "fbank": "#7f7f7f",
    "hcp_3L512": "#d62728",
    "hcp_3L1024": "#8c1d18",
    "hcp_3L512_untrained": "#ff9896",
    "hcp_3L1024_untrained": "#f4b6c2",
    "wav2vec2": "#1f77b4",
    "hubert": "#2ca02c",
    "wavlm": "#9467bd",
    "hubert_phoneme": "#ff7f0e",
}

MODEL_LABELS = {
    "fbank": "fbank (123d)",
    "hcp_3L512": "HCP E-prop (3x512)",
    "hcp_3L1024": "HCP E-prop (3x1024)",
    "hcp_3L512_untrained": "Untrained SNN (3x512)",
    "hcp_3L1024_untrained": "Untrained SNN (3x1024)",
    "wav2vec2": "Wav2Vec2-base",
    "hubert": "HuBERT-base",
    "wavlm": "WavLM-base+",
    "hubert_phoneme": "HuBERT-Phoneme (Sup)",
}


def get_model_color(m: str) -> str:
    return MODEL_COLORS.get(m, "#333333")


def get_model_label(m: str) -> str:
    return MODEL_LABELS.get(m, m)


def plot_layer_profiles_by_roi(
    models: Dict[str, Dict[str, np.ndarray]],
    roi_arr: np.ndarray,
    resp_mask: np.ndarray,
    out_path: str,
    target_rois: List[str],
) -> None:
    """主要 ROI ごとに、全モデルの正規化層深さ (0..1) に対する平均 r ± s.e.m. をプロット"""
    n_rois = len(target_rois)
    fig, axes = plt.subplots(1, n_rois, figsize=(4.6 * n_rois, 4.4), sharey=True)
    if n_rois == 1:
        axes = [axes]

    legend_ax = None
    for ax, roi in zip(axes, target_rois):
        mask = (roi_arr == roi) & resp_mask
        n_e = int(mask.sum())
        if n_e == 0:
            ax.set_title(f"{ROI_DISPLAY.get(roi, roi)} (n=0)")
            continue
        if legend_ax is None:
            legend_ax = ax

        # fbank 水平線
        if "fbank" in models and "layer_00" in models["fbank"]:
            fb_r = models["fbank"]["layer_00"][mask]
            fb_mean = float(fb_r.mean())
            fb_sem = float(fb_r.std(ddof=1) / np.sqrt(max(1, n_e))) if n_e > 1 else 0.0
            ax.axhline(fb_mean, color=get_model_color("fbank"), linestyle="--", linewidth=1.6,
                       label=f"fbank ({fb_mean:.3f})")
            ax.axhspan(fb_mean - fb_sem, fb_mean + fb_sem, color=get_model_color("fbank"), alpha=0.12)

        # 各モデルの層プロファイル
        for m in models.keys():
            if m == "fbank":
                continue
            num_layers = get_numeric_layers(models[m])
            if not num_layers:
                continue
            x = np.linspace(0.0, 1.0, len(num_layers)) if len(num_layers) > 1 else np.array([0.5])
            means = np.array([models[m][l][mask].mean() for l in num_layers])
            sems = np.array([
                models[m][l][mask].std(ddof=1) / np.sqrt(max(1, n_e)) if n_e > 1 else 0.0
                for l in num_layers
            ])
            is_hcp = m.startswith("hcp_") and ("untrained" not in m)
            is_unt = "untrained" in m
            lw = 2.6 if is_hcp else (2.0 if is_unt else 1.7)
            ls = ":" if is_unt else "-"
            marker = "o" if (is_hcp or is_unt) else "s"
            ms = 6 if (is_hcp or is_unt) else 3.5

            ax.plot(x, means, label=get_model_label(m), color=get_model_color(m),
                    linewidth=lw, linestyle=ls, marker=marker, markersize=ms)
            ax.fill_between(x, means - sems, means + sems, color=get_model_color(m), alpha=0.14)

            if is_hcp and "layer_all" in models[m]:
                all_m = float(models[m]["layer_all"][mask].mean())
                ax.scatter([1.05], [all_m], color=get_model_color(m), marker="*", s=130,
                           zorder=6, label=f"{get_model_label(m)} [all]")

        ax.set_title(f"{ROI_DISPLAY.get(roi, roi)}\n(responsive n={n_e})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Relative Layer Depth (0=early, 1=deep)", fontsize=9.5)
        ax.set_xlim(-0.05, 1.12)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Encoding Pearson r (mean ± s.e.m.)", fontsize=10.5)
    if legend_ax is not None:
        handles, labels = legend_ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Layer-wise ECoG Encoding Profiles by Cortical ROI (Auditory-Responsive Union)",
                 fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.11, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roi_bar_comparison(
    models: Dict[str, Dict[str, np.ndarray]],
    roi_arr: np.ndarray,
    resp_mask: np.ndarray,
    out_path: str,
) -> None:
    """全 ROI における各モデル (ベスト層) の平均 r を All / Responsive Union の 2 段棒グラフで比較"""
    model_order = [m for m in [
        "fbank", "hcp_3L512_untrained", "hcp_3L512", "hcp_3L1024_untrained", "hcp_3L1024",
        "wav2vec2", "hubert", "wavlm", "hubert_phoneme"
    ] if m in models]
    for m in models:
        if m not in model_order:
            model_order.append(m)

    best_global = pick_best_layer_per_model(models, resp_mask, prefer_all_for_hcp=True)

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.2), sharex=True)
    subsets = [
        ("Auditory-Responsive Union Electrodes (r > threshold in any model)", resp_mask),
        ("All Electrodes (including non-auditory)", np.ones_like(resp_mask, dtype=bool)),
    ]

    x = np.arange(len(ROI_ORDER))
    n_m = len(model_order)
    width = 0.82 / max(1, n_m)

    for ax, (title, sub_mask) in zip(axes, subsets):
        for i, m in enumerate(model_order):
            lname, r_vec = best_global[m]
            means = []
            sems = []
            for roi in ROI_ORDER:
                msk = (roi_arr == roi) & sub_mask
                n_e = int(msk.sum())
                if n_e > 0:
                    vals = r_vec[msk]
                    means.append(float(vals.mean()))
                    sems.append(float(vals.std(ddof=1) / np.sqrt(n_e)) if n_e > 1 else 0.0)
                else:
                    means.append(0.0)
                    sems.append(0.0)
            offset = (i - (n_m - 1) / 2.0) * width
            lbl = f"{get_model_label(m)} ({lname})"
            ax.bar(x + offset, means, width=width * 0.92, yerr=sems, capsize=2,
                   color=get_model_color(m), alpha=0.9, label=lbl, edgecolor="black", linewidth=0.4)

        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylabel("Mean Pearson r (± s.e.m.)", fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)

    xticks_labels = []
    for roi in ROI_ORDER:
        n_all = int((roi_arr == roi).sum())
        n_resp = int(((roi_arr == roi) & resp_mask).sum())
        xticks_labels.append(f"{ROI_DISPLAY.get(roi, roi)}\n(resp:{n_resp} / all:{n_all})")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(xticks_labels, fontsize=9)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.08, 1, 0.98])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_hcp_advantage_scatter(
    models: Dict[str, Dict[str, np.ndarray]],
    roi_arr: np.ndarray,
    resp_mask: np.ndarray,
    hcp_key: str,
    unt_key: Optional[str],
    out_path: str,
) -> None:
    """STG / Early Auditory を中心とした電極単位の散布図: HCP vs Untrained, HCP vs fbank"""
    if hcp_key not in models:
        return

    pairs = []
    if unt_key and unt_key in models:
        if "layer_03" in models[hcp_key] and "layer_03" in models[unt_key]:
            pairs.append((
                f"{get_model_label(hcp_key)} [L3]", models[hcp_key]["layer_03"],
                f"{get_model_label(unt_key)} [L3]", models[unt_key]["layer_03"],
                "HCP L3 vs Untrained L3",
            ))
        if "layer_all" in models[hcp_key] and "layer_all" in models[unt_key]:
            pairs.append((
                f"{get_model_label(hcp_key)} [all]", models[hcp_key]["layer_all"],
                f"{get_model_label(unt_key)} [all]", models[unt_key]["layer_all"],
                "HCP [all] vs Untrained [all]",
            ))
    if "fbank" in models and "layer_00" in models["fbank"]:
        hcp_rep_name = "layer_all" if "layer_all" in models[hcp_key] else "layer_03"
        pairs.append((
            f"{get_model_label(hcp_key)} [{hcp_rep_name}]", models[hcp_key][hcp_rep_name],
            "fbank (123d)", models["fbank"]["layer_00"],
            f"HCP [{hcp_rep_name}] vs Acoustic fbank",
        ))

    if not pairs:
        return

    roi_palette = {
        "Early_Auditory": "#e41a1c",
        "STG": "#377eb8",
        "MTG": "#4daf4a",
        "IFG": "#984ea3",
        "SM": "#ff7f00",
        "IPL": "#a65628",
        "Other": "#bbbbbb",
    }

    fig, axes = plt.subplots(1, len(pairs), figsize=(5.2 * len(pairs), 4.8))
    if len(pairs) == 1:
        axes = [axes]

    for ax, (y_lbl, y_vec, x_lbl, x_vec, title) in zip(axes, pairs):
        for roi in ["Other", "IPL", "SM", "IFG", "MTG", "STG", "Early_Auditory"]:
            msk = (roi_arr == roi) & resp_mask
            if not np.any(msk):
                continue
            alpha = 0.45 if roi == "Other" else 0.85
            size = 18 if roi == "Other" else 34
            ax.scatter(x_vec[msk], y_vec[msk], c=roi_palette[roi], label=roi, s=size, alpha=alpha, edgecolors="none")

        lim_max = max(float(x_vec[resp_mask].max()), float(y_vec[resp_mask].max())) + 0.03
        lim_min = min(0.0, float(x_vec[resp_mask].min()), float(y_vec[resp_mask].min())) - 0.02
        ax.plot([lim_min, lim_max], [lim_min, lim_max], "k--", linewidth=1.0, alpha=0.7)
        ax.set_xlim(lim_min, lim_max)
        ax.set_ylim(lim_min, lim_max)

        aud_msk = np.isin(roi_arr, ["Early_Auditory", "STG"]) & resp_mask
        if np.any(aud_msk):
            md, _, pval = run_paired_wilcoxon(y_vec[aud_msk], x_vec[aud_msk])
            win_pct = 100.0 * float((y_vec[aud_msk] > x_vec[aud_msk]).mean())
            ax.text(
                0.04, 0.94,
                f"EarlyAud+STG (n={int(aud_msk.sum())}):\nΔr={md:+.4f}, win={win_pct:.1f}%\nWilcoxon p={pval:.2e}",
                transform=ax.transAxes, fontsize=8.5, verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="gray"),
            )

        ax.set_xlabel(x_lbl, fontsize=9.5)
        ax.set_ylabel(y_lbl, fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.07, 1, 0.98])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_brain_maps(
    models: Dict[str, Dict[str, np.ndarray]],
    mni_mm: np.ndarray,
    resp_mask: np.ndarray,
    hcp_key: str,
    unt_key: Optional[str],
    out_path: str,
) -> None:
    """nilearn.plotting.plot_markers でガラス脳上に r および差分 Δr を可視化"""
    valid_mni = np.all(np.isfinite(mni_mm), axis=1) & resp_mask
    if int(valid_mni.sum()) < 5 or hcp_key not in models:
        return

    coords = mni_mm[valid_mni]
    hcp_all = models[hcp_key].get("layer_all", models[hcp_key].get("layer_03"))
    assert hcp_all is not None

    panels: List[Tuple[str, np.ndarray, str, float, float]] = [
        (f"{get_model_label(hcp_key)} [all] (r)", hcp_all[valid_mni], "hot_r", 0.0, 0.45),
    ]
    if "fbank" in models and "layer_00" in models["fbank"]:
        diff_fb = hcp_all[valid_mni] - models["fbank"]["layer_00"][valid_mni]
        panels.append((f"{get_model_label(hcp_key)} - fbank (Δr)", diff_fb, "coolwarm", -0.10, 0.10))
    if unt_key and unt_key in models and "layer_03" in models[hcp_key] and "layer_03" in models[unt_key]:
        diff_unt = models[hcp_key]["layer_03"][valid_mni] - models[unt_key]["layer_03"][valid_mni]
        panels.append(("HCP L3 - Untrained L3 (Δr)", diff_unt, "coolwarm", -0.06, 0.06))
    if "wavlm" in models:
        wl_best = max(models["wavlm"].items(), key=lambda kv: float(kv[1][valid_mni].mean()))
        panels.append((f"WavLM-base+ [{wl_best[0]}] (r)", wl_best[1][valid_mni], "hot_r", 0.0, 0.45))

    fig, axes = plt.subplots(len(panels), 1, figsize=(10.5, 3.3 * len(panels)))
    if len(panels) == 1:
        axes = [axes]

    for ax, (title, vals, cmap, vmin, vmax) in zip(axes, panels):
        plotting.plot_markers(
            node_values=vals,
            node_coords=coords,
            node_size=28,
            node_cmap=cmap,
            node_vmin=vmin,
            node_vmax=vmax,
            display_mode="lzr",
            colorbar=True,
            title=title,
            axes=ax,
        )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 4. メイン処理
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ROI-based analysis and plotting for Phase 1 Podcast ECoG Encoding.")
    parser.add_argument("--npz", type=str, required=True, help="Path to encoding_r_per_electrode.npz")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for ROI CSVs, stats, and figures")
    parser.add_argument("--hcp_model", type=str, default="hcp_3L512", help="Primary HCP model tag in npz (default: hcp_3L512)")
    parser.add_argument("--atlas_source", type=str, default="aal", choices=["aal", "harvard_oxford", "auto"],
                        help="Anatomical atlas source: 'aal' (SPM12, default), 'harvard_oxford', or 'auto'")
    parser.add_argument("--ho_atlas", type=str, default="cort-maxprob-thr25-2mm",
                        help="Harvard-Oxford cortical atlas name when atlas_source is harvard_oxford/auto")
    parser.add_argument("--search_radius_mm", type=float, default=8.0,
                        help="Nearest-cortical-voxel search radius in mm for surface ECoG electrodes (default: 8.0)")
    parser.add_argument("--resp_threshold", type=float, default=0.10,
                        help="Auditory-responsive union threshold: r > threshold in ANY model (default: 0.10)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("=== [1/5] Loading Phase 1 Per-Electrode Results ===")
    npz = np.load(args.npz, allow_pickle=True)
    elec_subjects = [str(s) for s in npz["elec_subjects"]]
    elec_names = [str(s) for s in npz["elec_names"]]
    elec_mni_raw = npz["elec_mni"].astype(np.float32)
    models = parse_npz_models(npz)
    n_elec = len(elec_subjects)
    print(f"  Loaded {n_elec} electrodes and {len(models)} models: {list(models.keys())}")

    print(f"\n=== [2/5] Assigning Anatomical ROIs (atlas_source={args.atlas_source}) ===")
    used_source, atlas_labels, roi_groups, snap_dists, mni_mm = assign_anatomical_rois(
        elec_mni_raw,
        atlas_source=args.atlas_source,
        ho_atlas_name=args.ho_atlas,
        search_radius_mm=args.search_radius_mm,
    )
    roi_arr = np.asarray(roi_groups)

    # 中立な音声応答電極マスク (全モデル・全層の最大 r が resp_threshold を超える電極 = Union)
    max_r_any = np.full(n_elec, -np.inf, dtype=np.float32)
    for ldict in models.values():
        for r_vec in ldict.values():
            max_r_any = np.maximum(max_r_any, r_vec)
    resp_mask = max_r_any > args.resp_threshold

    print(f"\n  ROI Distribution [Atlas={used_source}] (Total={n_elec}, Responsive Union [r>{args.resp_threshold:.2f}]={int(resp_mask.sum())}):")
    for roi in ROI_ORDER:
        n_all = int((roi_arr == roi).sum())
        n_resp = int(((roi_arr == roi) & resp_mask).sum())
        pct = 100.0 * n_resp / max(1, n_all)
        print(f"    {roi:16s}: total={n_all:4d} | responsive={n_resp:3d} ({pct:5.1f}%)")

    # 電極ごとの ROI 割り当てテーブルを保存
    best_all_models = pick_best_layer_per_model(models, resp_mask, prefer_all_for_hcp=True)
    elec_rows = []
    for i in range(n_elec):
        row = {
            "subject": elec_subjects[i],
            "channel": elec_names[i],
            "mni_x": float(mni_mm[i, 0]),
            "mni_y": float(mni_mm[i, 1]),
            "mni_z": float(mni_mm[i, 2]),
            "atlas_label": atlas_labels[i],
            "roi": roi_groups[i],
            "snap_dist_mm": None if np.isnan(snap_dists[i]) else float(snap_dists[i]),
            "max_r_any_model": float(max_r_any[i]),
            "is_responsive": bool(resp_mask[i]),
        }
        for m, (lname, r_vec) in best_all_models.items():
            row[f"r_{m}_{lname}"] = float(r_vec[i])
        elec_rows.append(row)
    pd.DataFrame(elec_rows).to_csv(os.path.join(args.out_dir, "electrode_roi_assignments.csv"), index=False)

    print("\n=== [3/5] Computing ROI x Model x Layer Summary Tables ===")
    summary_rows = []
    for subset_name, sub_mask in [
        ("responsive_union", resp_mask),
        ("all_electrodes", np.ones(n_elec, dtype=bool)),
    ]:
        roi_sets = [(roi, (roi_arr == roi) & sub_mask) for roi in ROI_ORDER]
        roi_sets.append(("EarlyAud_plus_STG", np.isin(roi_arr, ["Early_Auditory", "STG"]) & sub_mask))
        roi_sets.append(("ALL_COMBINED", sub_mask))

        for roi_name, msk in roi_sets:
            n_e = int(msk.sum())
            if n_e == 0:
                continue
            for m, ldict in models.items():
                for lname in sorted(ldict.keys(), key=layer_sort_key):
                    vals = ldict[lname][msk]
                    summary_rows.append({
                        "subset": subset_name,
                        "roi": roi_name,
                        "n_electrodes": n_e,
                        "model": m,
                        "layer": lname,
                        "mean_r": float(vals.mean()),
                        "sem_r": float(vals.std(ddof=1) / np.sqrt(n_e)) if n_e > 1 else 0.0,
                        "median_r": float(np.median(vals)),
                        "max_r": float(vals.max()),
                        "n_r_gt_01": int((vals > 0.1).sum()),
                        "n_r_gt_02": int((vals > 0.2).sum()),
                    })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(args.out_dir, "roi_model_summary.csv")
    summary_df.to_csv(summary_csv, index=False)

    print(f"\n  --- Key Comparison on Auditory-Responsive Union (r > {args.resp_threshold:.2f}) ---")
    focus_rois = ["Early_Auditory", "STG", "EarlyAud_plus_STG", "MTG", "IFG", "SM", "Other"]
    for roi_name in focus_rois:
        sub_df = summary_df[(summary_df["subset"] == "responsive_union") & (summary_df["roi"] == roi_name)]
        if sub_df.empty:
            continue
        n_e = int(sub_df["n_electrodes"].iloc[0])
        print(f"\n  [ROI: {roi_name} (n={n_e})]")
        for m in models.keys():
            m_df = sub_df[sub_df["model"] == m]
            if m.startswith("hcp_"):
                for _, r in m_df.iterrows():
                    print(f"    {m:22s} | {r['layer']:9s} | mean_r={r['mean_r']:.4f} ± {r['sem_r']:.4f} | med={r['median_r']:.4f} | max={r['max_r']:.4f}")
            else:
                best_row = m_df.loc[m_df["mean_r"].idxmax()]
                print(f"    {m:22s} | {best_row['layer']:9s} | mean_r={best_row['mean_r']:.4f} ± {best_row['sem_r']:.4f} | med={best_row['median_r']:.4f} | max={best_row['max_r']:.4f}")

    print("\n=== [4/5] Running Paired Wilcoxon Tests with FDR Correction ===")
    hcp_key = args.hcp_model
    unt_key = f"{hcp_key}_untrained" if f"{hcp_key}_untrained" in models else None

    stat_rows = []
    test_rois = [
        ("Early_Auditory", (roi_arr == "Early_Auditory") & resp_mask),
        ("STG", (roi_arr == "STG") & resp_mask),
        ("EarlyAud_plus_STG", np.isin(roi_arr, ["Early_Auditory", "STG"]) & resp_mask),
        ("MTG", (roi_arr == "MTG") & resp_mask),
        ("IFG", (roi_arr == "IFG") & resp_mask),
        ("SM", (roi_arr == "SM") & resp_mask),
        ("ALL_RESPONSIVE", resp_mask),
    ]

    comparisons = []
    if hcp_key in models:
        if unt_key:
            for l in ("layer_01", "layer_02", "layer_03", "layer_all"):
                if l in models[hcp_key] and l in models[unt_key]:
                    comparisons.append((f"{hcp_key}:{l} vs {unt_key}:{l}", models[hcp_key][l], models[unt_key][l]))
        if "layer_03" in models[hcp_key] and "layer_01" in models[hcp_key]:
            comparisons.append((f"{hcp_key}:layer_03 vs {hcp_key}:layer_01", models[hcp_key]["layer_03"], models[hcp_key]["layer_01"]))
        if "fbank" in models and "layer_00" in models["fbank"]:
            for l in ("layer_03", "layer_all"):
                if l in models[hcp_key]:
                    comparisons.append((f"{hcp_key}:{l} vs fbank:layer_00", models[hcp_key][l], models["fbank"]["layer_00"]))
        for ssl_m in ("wav2vec2", "hubert", "wavlm", "hubert_phoneme"):
            if ssl_m in models and "layer_all" in models[hcp_key]:
                best_l, best_vec = best_all_models[ssl_m]
                comparisons.append((f"{hcp_key}:layer_all vs {ssl_m}:{best_l}", models[hcp_key]["layer_all"], best_vec))

    for roi_name, msk in test_rois:
        n_e = int(msk.sum())
        if n_e < 5:
            continue
        for comp_name, vec_a, vec_b in comparisons:
            md, med_d, pval = run_paired_wilcoxon(vec_a[msk], vec_b[msk])
            win_rate = float((vec_a[msk] > vec_b[msk]).mean())
            stat_rows.append({
                "roi": roi_name,
                "n_electrodes": n_e,
                "comparison": comp_name,
                "mean_A": float(vec_a[msk].mean()),
                "mean_B": float(vec_b[msk].mean()),
                "mean_diff_A_minus_B": md,
                "median_diff_A_minus_B": med_d,
                "win_rate_A": win_rate,
                "p_value": pval,
            })

    stat_df = pd.DataFrame(stat_rows)
    if not stat_df.empty:
        _, qvals, _, _ = multipletests(stat_df["p_value"].values, method="fdr_bh")
        stat_df["q_value_fdr"] = qvals
        stat_df["sig_fdr_005"] = stat_df["q_value_fdr"] < 0.05
        stat_csv = os.path.join(args.out_dir, "statistical_tests.csv")
        stat_df.to_csv(stat_csv, index=False)

        print("\n  --- Key Statistical Tests (EarlyAud_plus_STG, STG & ALL_RESPONSIVE) ---")
        show_df = stat_df[stat_df["roi"].isin(["EarlyAud_plus_STG", "STG", "ALL_RESPONSIVE"])]
        for _, r in show_df.iterrows():
            star = "*" if r["q_value_fdr"] < 0.05 else " "
            print(
                f"  [{r['roi']:17s} n={int(r['n_electrodes']):3d}] {r['comparison']:44s} "
                f"| Δr={r['mean_diff_A_minus_B']:+.4f} | win={100*r['win_rate_A']:5.1f}% "
                f"| q={r['q_value_fdr']:.2e} {star}"
            )

    print("\n=== [5/5] Generating Figures ===")
    fig1_path = os.path.join(args.out_dir, "fig1_layer_profiles_by_roi.png")
    plot_layer_profiles_by_roi(
        models, roi_arr, resp_mask, fig1_path,
        target_rois=["Early_Auditory", "STG", "IFG", "SM"],
    )
    print(f"  Saved: {fig1_path}")

    fig2_path = os.path.join(args.out_dir, "fig2_roi_model_comparison_bar.png")
    plot_roi_bar_comparison(models, roi_arr, resp_mask, fig2_path)
    print(f"  Saved: {fig2_path}")

    fig3_path = os.path.join(args.out_dir, "fig3_hcp_advantage_scatter.png")
    plot_hcp_advantage_scatter(models, roi_arr, resp_mask, hcp_key, unt_key, fig3_path)
    print(f"  Saved: {fig3_path}")

    fig4_path = os.path.join(args.out_dir, "fig4_brain_maps.png")
    plot_brain_maps(models, mni_mm, resp_mask, hcp_key, unt_key, fig4_path)
    print(f"  Saved: {fig4_path}")

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "npz": os.path.abspath(args.npz),
        "atlas_source_requested": args.atlas_source,
        "atlas_source_used": used_source,
        "search_radius_mm": args.search_radius_mm,
        "resp_threshold": args.resp_threshold,
        "n_electrodes_total": n_elec,
        "n_electrodes_responsive_union": int(resp_mask.sum()),
        "roi_counts_total": {roi: int((roi_arr == roi).sum()) for roi in ROI_ORDER},
        "roi_counts_responsive": {roi: int(((roi_arr == roi) & resp_mask).sum()) for roi in ROI_ORDER},
    }
    with open(os.path.join(args.out_dir, "roi_analysis_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"\n[All Done] ROI analysis saved to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
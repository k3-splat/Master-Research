#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick Firing-Rate, Dead-Neuron & Onset-Latency Sanity Check for Untrained 6x512 HCP E-prop
on BOTH Podcast (continuous 20s + 5s context) and TIMIT (short isolated utterances with reset).

Loads the base config from an existing 3x512 checkpoint, adapts it to N layers
(default: 6x512 with extended time constants), and evaluates:
  1. Podcast 16 kHz audio (continuous sliding window, default: 60s)
  2. TIMIT utterances (short isolated utterances with state reset, default: 64 utterances)
     Supports:
       - Preprocessed timit_v1 pickle format (<timit_dir>/<split>/filter_banks.pickle + train_norm_stats.npz)
       - HP_E-prop src_cpc/dataset.py
       - Preprocessed .h5 / .npz / .npy / .pt files
       - Raw TIMIT .wav / .WAV files

Usage:
    python3 check_untrained_6L512_fr.py \
        --audio_wav /home/keitaro-sunagawa/Master-Research/Code/comparison_basemodel/data/processed/podcast_ecog_50hz/podcast_16k.wav \
        --timit_dir /home/keitaro-sunagawa/Master-Research/Code/HP_E-prop/data/processed/timit_v1 \
        --base_checkpoint /home/keitaro-sunagawa/Master-Research/Code/HP_E-prop/runs/hcp_eprop_3L512_cpc_intra_h468_6912_81216_10ep_20261216_174859/best_model.pt \
        --hpeprop_dir /home/keitaro-sunagawa/Master-Research/Code/HP_E-prop
"""

from __future__ import annotations

import argparse
import copy
import glob
import os
import pickle
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from python_speech_features import delta, fbank
from scipy.io import wavfile


# =============================================================================
# 1. Audio / Fbank Utilities
# =============================================================================
def compute_timit_fbank_100hz(wav: np.ndarray, fs: int = 16000) -> np.ndarray:
    """TIMIT 同一仕様の 123 次元 log-mel fbank (40 mel + 1 energy + d1 + d2) を 100 Hz で抽出"""
    if int(fs) != 16000:
        raise ValueError(f"Expected 16000 Hz audio, got {fs} Hz")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)

    fbs, energy = fbank(
        wav,
        samplerate=16000,
        winlen=0.025,
        winstep=0.010,
        nfilt=40,
        preemph=0.97,
        winfunc=np.hamming,
    )
    eps = np.finfo(np.float64).eps
    log_fbs = np.log(np.maximum(fbs, eps))
    log_energy = np.log(np.maximum(energy, eps))
    log_fbank_41 = np.concatenate([log_fbs, log_energy[:, None]], axis=1)

    fb_d1 = delta(log_fbank_41, 2)
    fb_d2 = delta(fb_d1, 2)
    return np.concatenate([log_fbank_41, fb_d1, fb_d2], axis=1).astype(np.float32)


def extract_podcast_fbank_100hz(wav_path: str, duration_sec: float = 60.0) -> np.ndarray:
    """podcast_16k.wav の先頭 duration_sec 秒から正規化済み 123 次元 fbank (100 Hz) を抽出"""
    fs, wav = wavfile.read(wav_path)
    max_samples = min(len(wav), int(round(duration_sec * fs)))
    fb_123 = compute_timit_fbank_100hz(wav[:max_samples], fs=int(fs))
    mean = fb_123.mean(axis=0, keepdims=True)
    std = np.maximum(fb_123.std(axis=0, keepdims=True), 1e-10)
    return ((fb_123 - mean) / std).astype(np.float32)


def _find_norm_stats(timit_dir: str, feat_dim: int = 123) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """train_norm_stats.npz を探して (mean, std) を返す"""
    candidates = [
        os.path.join(timit_dir, "train_norm_stats.npz"),
        os.path.join(os.path.dirname(timit_dir.rstrip("/")), "train_norm_stats.npz"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            st = np.load(p)
            for mk, sk in (
                ("fbank_mean", "fbank_std"),
                ("filter_banks_mean", "filter_banks_std"),
                ("mean", "std"),
            ):
                if mk in st and sk in st:
                    m = st[mk].astype(np.float32).reshape(-1)
                    s = np.maximum(st[sk].astype(np.float32).reshape(-1), 1e-10)
                    if m.shape[0] == feat_dim and s.shape[0] == feat_dim:
                        return m, s
    return None


def _normalize_if_raw(utts: List[np.ndarray], timit_dir: str) -> List[np.ndarray]:
    """既に Z-score 済みかどうかを判定し、未正規化であれば train_norm_stats またはバッチ統計で正規化"""
    cat = np.concatenate(utts[: min(16, len(utts))], axis=0)
    abs_mean = float(np.abs(cat.mean(axis=0)).mean())
    avg_std = float(cat.std(axis=0).mean())
    if abs_mean < 0.5 and 0.4 < avg_std < 2.0:
        print(f"  [TIMIT] Features already normalized (mean_abs={abs_mean:.3f}, std={avg_std:.3f}).")
        return utts

    feat_dim = utts[0].shape[1]
    stats = _find_norm_stats(timit_dir, feat_dim=feat_dim)
    if stats is not None:
        mean, std = stats
        print("  [TIMIT] Applied train_norm_stats.npz normalization.")
        return [((u - mean[None, :]) / std[None, :]).astype(np.float32) for u in utts]

    mean = cat.mean(axis=0, keepdims=True)
    std = np.maximum(cat.std(axis=0, keepdims=True), 1e-10)
    print("  [TIMIT] Applied sample-wise Z-score normalization (train_norm_stats.npz not found).")
    return [((u - mean) / std).astype(np.float32) for u in utts]


def _coerce_fbank_array(obj: Any, expected_dim: int = 123) -> Optional[np.ndarray]:
    arr = obj.detach().cpu().numpy() if torch.is_tensor(obj) else np.asarray(obj)
    if arr.ndim != 2:
        return None
    if arr.shape[1] == expected_dim:
        return arr.astype(np.float32)
    if arr.shape[0] == expected_dim and arr.shape[1] != expected_dim:
        return arr.T.astype(np.float32)
    return None


def load_timit_utterances_100hz(
    timit_dir: str,
    hpeprop_dir: str,
    split: str = "train",
    n_utts: int = 64,
    seed: int = 42,
) -> Tuple[List[np.ndarray], str]:
    """
    TIMIT データディレクトリから最大 n_utts 発話分の 100 Hz fbank (T_i, 123) リストを読み込む。
    以下の形式を順に自動検出する:
      1. 前処理済み filter_banks.pickle (<timit_dir>/<split>/filter_banks.pickle)
      2. HP_E-prop/src_cpc/dataset.py
      3. 前処理済み .h5 / .npz / .npy / .pt
      4. 生音声ファイル (.wav / .WAV)
    """
    rng = np.random.default_rng(seed)
    timit_dir = os.path.abspath(timit_dir)
    if not os.path.exists(timit_dir):
        raise FileNotFoundError(f"TIMIT directory not found: {timit_dir}")

    # --- Method 1: filter_banks.pickle (timit_v1 標準形式) ---
    pkl_candidates = [
        os.path.join(timit_dir, split, "filter_banks.pickle"),
        os.path.join(timit_dir, split.upper(), "filter_banks.pickle"),
        os.path.join(timit_dir, "filter_banks.pickle"),
    ]
    for pkl_path in pkl_candidates:
        if os.path.isfile(pkl_path):
            with open(pkl_path, "rb") as f:
                raw_obj = pickle.load(f)
            if isinstance(raw_obj, dict):
                items = list(raw_obj.values())
            elif isinstance(raw_obj, (list, tuple)):
                items = list(raw_obj)
            else:
                items = []

            if items:
                idxs = rng.choice(len(items), size=min(n_utts, len(items)), replace=False)
                utts: List[np.ndarray] = []
                for idx in idxs:
                    arr = _coerce_fbank_array(items[int(idx)], expected_dim=123)
                    if arr is not None:
                        utts.append(arr)
                if utts:
                    return _normalize_if_raw(utts, timit_dir), f"Pickle ({os.path.relpath(pkl_path, timit_dir)})"

    # --- Method 2: HP_E-prop/src_cpc/dataset.py 経由 ---
    src_cpc = os.path.join(os.path.abspath(hpeprop_dir), "src_cpc")
    if src_cpc not in sys.path:
        sys.path.insert(0, src_cpc)
    try:
        import dataset as hp_dataset  # type: ignore

        for cls_name in ("TIMITDataset", "TimitDataset", "TIMITFbankDataset"):
            ds_cls = getattr(hp_dataset, cls_name, None)
            if ds_cls is None:
                continue
            for kwargs in (
                {"data_dir": timit_dir, "split": split, "feature_type": "fbank"},
                {"data_dir": timit_dir, "split": split},
                {"root": timit_dir, "split": split},
            ):
                try:
                    ds = ds_cls(**kwargs)
                    if len(ds) == 0:
                        continue
                    idxs = rng.choice(len(ds), size=min(n_utts, len(ds)), replace=False)
                    utts = []
                    for idx in idxs:
                        item = ds[int(idx)]
                        feat = None
                        if isinstance(item, dict):
                            for k in ("fbank", "features", "feat", "x", "input"):
                                if k in item:
                                    feat = item[k]
                                    break
                        elif isinstance(item, (tuple, list)) and len(item) > 0:
                            feat = item[0]
                        else:
                            feat = item
                        if feat is None:
                            continue
                        arr = _coerce_fbank_array(feat, expected_dim=123)
                        if arr is not None:
                            utts.append(arr)
                    if utts:
                        return utts, f"HP_E-prop dataset.py ({cls_name}, split={split})"
                except Exception:
                    continue
    except Exception:
        pass

    # --- Method 3: 前処理済み .h5 / .npz / .npy / .pt を探索 ---
    split_dirs = [
        os.path.join(timit_dir, split),
        os.path.join(timit_dir, split.upper()),
        timit_dir,
    ]

    for base in split_dirs:
        if not os.path.isdir(base):
            continue
        h5_files = sorted(glob.glob(os.path.join(base, f"*{split}*.h5")) + glob.glob(os.path.join(base, "*.h5")))
        if h5_files:
            import h5py

            for hf in h5_files:
                try:
                    with h5py.File(hf, "r") as f:
                        grp = f[split] if split in f and isinstance(f[split], h5py.Group) else f
                        u_keys = [
                            k for k in grp.keys()
                            if isinstance(grp[k], h5py.Dataset) and grp[k].ndim == 2 and grp[k].shape[1] == 123
                        ]
                        if u_keys:
                            chosen = rng.choice(u_keys, size=min(n_utts, len(u_keys)), replace=False)
                            utts = [np.asarray(grp[k], dtype=np.float32) for k in chosen]
                            return _normalize_if_raw(utts, timit_dir), f"HDF5 ({os.path.basename(hf)})"
                except Exception:
                    continue

    for base in split_dirs:
        if not os.path.isdir(base):
            continue
        npz_files = sorted(glob.glob(os.path.join(base, "**", "*.npz"), recursive=True))
        npz_files = [p for p in npz_files if "norm_stats" not in os.path.basename(p).lower()]
        if npz_files:
            chosen = rng.choice(npz_files, size=min(n_utts, len(npz_files)), replace=False)
            utts = []
            for p in chosen:
                try:
                    d = np.load(p)
                    for k in ("fbank", "features", "feat", "x"):
                        if k in d:
                            arr = _coerce_fbank_array(d[k], expected_dim=123)
                            if arr is not None:
                                utts.append(arr)
                                break
                    else:
                        for k in d.files:
                            arr = _coerce_fbank_array(d[k], expected_dim=123)
                            if arr is not None:
                                utts.append(arr)
                                break
                except Exception:
                    continue
            if utts:
                return _normalize_if_raw(utts, timit_dir), f"Per-utterance NPZ ({base})"

        npy_files = sorted(glob.glob(os.path.join(base, "**", "*.npy"), recursive=True))
        if npy_files:
            chosen = rng.choice(npy_files, size=min(n_utts, len(npy_files)), replace=False)
            utts = []
            for p in chosen:
                try:
                    arr = _coerce_fbank_array(np.load(p), expected_dim=123)
                    if arr is not None:
                        utts.append(arr)
                except Exception:
                    continue
            if utts:
                return _normalize_if_raw(utts, timit_dir), f"Per-utterance NPY ({base})"

    for pt_cand in (
        os.path.join(timit_dir, f"{split}.pt"),
        os.path.join(timit_dir, f"{split}_fbank.pt"),
        os.path.join(timit_dir, f"{split}_data.pt"),
    ):
        if os.path.isfile(pt_cand):
            obj = torch.load(pt_cand, map_location="cpu", weights_only=False)
            seq_list = obj.get("fbank", obj.get("features", [])) if isinstance(obj, dict) else obj
            if isinstance(seq_list, (list, tuple)) and len(seq_list) > 0:
                idxs = rng.choice(len(seq_list), size=min(n_utts, len(seq_list)), replace=False)
                utts = []
                for idx in idxs:
                    el = seq_list[int(idx)]
                    if isinstance(el, dict):
                        el = el.get("fbank", el.get("features", el.get("x")))
                    arr = _coerce_fbank_array(el, expected_dim=123)
                    if arr is not None:
                        utts.append(arr)
                if utts:
                    return _normalize_if_raw(utts, timit_dir), f"PyTorch PT ({os.path.basename(pt_cand)})"

    # --- Method 4: 生 WAV ファイルからオンザフライ抽出 ---
    wav_files: List[str] = []
    for base in split_dirs:
        if os.path.isdir(base):
            wav_files = sorted(
                glob.glob(os.path.join(base, "**", "*.wav"), recursive=True)
                + glob.glob(os.path.join(base, "**", "*.WAV"), recursive=True)
            )
            if wav_files:
                break
    if wav_files:
        chosen = rng.choice(wav_files, size=min(n_utts, len(wav_files)), replace=False)
        utts = []
        for wp in chosen:
            try:
                fs, wav = wavfile.read(wp)
                utts.append(compute_timit_fbank_100hz(wav, fs=int(fs)))
            except Exception:
                continue
        if utts:
            return _normalize_if_raw(utts, timit_dir), f"Raw WAVs ({len(utts)} files)"

    raise RuntimeError(
        f"Could not find readable TIMIT 123-dim fbank or WAV files under: {timit_dir}\n"
        f"Checked filter_banks.pickle, dataset.py, .h5/.npz/.npy/.pt, and .wav files."
    )


# =============================================================================
# 2. Config Adaptation for N Layers
# =============================================================================
def adapt_config_for_n_layers(
    base_cfg_dict: Dict[str, Any],
    n_layers: int,
    hidden_size: int,
    tau_mem_min: float,
    tau_mem_max: float,
    tau_alif_min: float,
    tau_alif_max: float,
    alif_min: float,
    alif_max: float,
) -> Dict[str, Any]:
    """既存の 3 層 config 辞書を任意の層数・ニューロン数へ安全に拡張する"""
    cfg_dict = copy.deepcopy(base_cfg_dict)

    orig_n_layers = int(cfg_dict.get("n_layers", 3))
    if "layer_sizes" in cfg_dict and isinstance(cfg_dict["layer_sizes"], (list, tuple)):
        orig_n_layers = len(cfg_dict["layer_sizes"])

    default_6L_horizons = [
        [4, 6, 8],
        [6, 9, 12],
        [8, 12, 16],
        [12, 16, 20],
        [16, 22, 28],
        [20, 28, 36],
    ]

    modified_keys: List[str] = []

    if "n_layers" in cfg_dict:
        cfg_dict["n_layers"] = n_layers
        modified_keys.append(f"n_layers -> {n_layers}")

    for key, val in list(cfg_dict.items()):
        low = key.lower()

        if key in ("layer_sizes", "hidden_sizes"):
            cfg_dict[key] = [hidden_size] * n_layers
            modified_keys.append(f"{key} -> {[hidden_size] * n_layers}")
        elif key == "n_hidden":
            cfg_dict[key] = [hidden_size] * n_layers if isinstance(val, (list, tuple)) else hidden_size
            modified_keys.append(f"{key} -> {cfg_dict[key]}")
        elif "tau_mem" in low and isinstance(val, (list, tuple)):
            new_v = [round(float(x), 2) for x in np.geomspace(tau_mem_min, tau_mem_max, n_layers)]
            cfg_dict[key] = new_v
            modified_keys.append(f"{key} -> {new_v}")
        elif key == "tau_mem_min":
            cfg_dict[key] = float(tau_mem_min)
            modified_keys.append(f"{key} -> {tau_mem_min}")
        elif key == "tau_mem_max":
            cfg_dict[key] = float(tau_mem_max)
            modified_keys.append(f"{key} -> {tau_mem_max}")
        elif "tau_alif" in low and isinstance(val, (list, tuple)):
            new_v = [round(float(x), 2) for x in np.geomspace(tau_alif_min, tau_alif_max, n_layers)]
            cfg_dict[key] = new_v
            modified_keys.append(f"{key} -> {new_v}")
        elif key == "tau_alif_min":
            cfg_dict[key] = float(tau_alif_min)
            modified_keys.append(f"{key} -> {tau_alif_min}")
        elif key == "tau_alif_max":
            cfg_dict[key] = float(tau_alif_max)
            modified_keys.append(f"{key} -> {tau_alif_max}")
        elif "alif_ratio" in low and isinstance(val, (list, tuple)):
            new_v = [round(float(x), 3) for x in np.linspace(alif_min, alif_max, n_layers)]
            cfg_dict[key] = new_v
            modified_keys.append(f"{key} -> {new_v}")
        elif "horizon" in low and isinstance(val, (list, tuple)) and len(val) == orig_n_layers:
            if n_layers <= len(default_6L_horizons):
                new_v = [tuple(h) for h in default_6L_horizons[:n_layers]]
            else:
                new_v = [tuple(h) for h in default_6L_horizons] + [
                    tuple(default_6L_horizons[-1]) for _ in range(n_layers - len(default_6L_horizons))
                ]
            cfg_dict[key] = tuple(new_v)
            modified_keys.append(f"{key} -> {new_v}")
        elif isinstance(val, (list, tuple)) and len(val) == orig_n_layers and n_layers != orig_n_layers:
            ext = list(val) + [val[-1]] * max(0, n_layers - len(val))
            cfg_dict[key] = ext[:n_layers] if isinstance(val, list) else tuple(ext[:n_layers])
            modified_keys.append(f"{key} -> {cfg_dict[key]}")

    print("  [Adapted Config Overrides]")
    for item in modified_keys:
        print(f"    - {item}")
    return cfg_dict


# =============================================================================
# 3. Evaluation Routines (Podcast & TIMIT)
# =============================================================================
@torch.no_grad()
def evaluate_podcast_fr(
    net,
    cfg,
    fbank_100hz: np.ndarray,
    window_sec: float = 20.0,
    context_sec: float = 5.0,
) -> Dict[int, Dict[str, float]]:
    """Podcast 連続音声 (20s + 5s 左コンテキスト) での層別発火率を計測"""
    n_frames_100 = int(fbank_100hz.shape[0])
    core_100 = int(round(window_sec * 100))
    ctx_100 = int(round(context_sec * 100))
    repeat_steps = cfg.frame_repeat_steps
    n_layers = net.n_layers
    device = cfg.device

    windows: List[Tuple[int, int]] = []
    for s in range(0, n_frames_100, core_100):
        e = min(s + core_100, n_frames_100)
        if e - s >= 100:
            windows.append((s, e))

    max_len = max((e - s) + ctx_100 for s, e in windows)
    feat_batch = np.zeros((len(windows), max_len, fbank_100hz.shape[1]), dtype=np.float32)
    mask_batch = np.zeros((len(windows), max_len), dtype=np.float32)

    for i, (s, e) in enumerate(windows):
        win_len = e - s
        ctx_src_start = max(0, s - ctx_100)
        ctx_actual = s - ctx_src_start
        ctx_dst_start = ctx_100 - ctx_actual
        if ctx_actual > 0:
            feat_batch[i, ctx_dst_start:ctx_100] = fbank_100hz[ctx_src_start:s]
            mask_batch[i, ctx_dst_start:ctx_100] = 1.0
        feat_batch[i, ctx_100 : ctx_100 + win_len] = fbank_100hz[s:e]
        mask_batch[i, ctx_100 : ctx_100 + win_len] = 1.0

    feat_t = torch.from_numpy(feat_batch).to(device)
    mask_t = torch.from_numpy(mask_batch).to(device)

    res = net.forward_batch(
        feat_t,
        mask=mask_t,
        train=False,
        return_spikes=True,
        return_z_bar_bar=False,
    )

    neuron_spike_sums = [np.zeros(net.layer_sizes[k], dtype=np.float64) for k in range(n_layers)]
    total_core_steps = 0

    for i, (s, e) in enumerate(windows):
        win_len_100 = e - s
        step_start = ctx_100 * repeat_steps
        step_end = (ctx_100 + win_len_100) * repeat_steps
        total_core_steps += (step_end - step_start)
        for k in range(n_layers):
            sp = res[f"spikes_l{k + 1}"][i, step_start:step_end]
            neuron_spike_sums[k] += sp.sum(dim=0).cpu().numpy()

    model_sec = total_core_steps * (cfg.dt / 1000.0)
    real_sec = (total_core_steps / repeat_steps) * 0.010

    return _summarize_layer_spikes(neuron_spike_sums, model_sec, real_sec)


@torch.no_grad()
def evaluate_timit_fr(
    net,
    cfg,
    utts_100hz: List[np.ndarray],
    batch_size: int = 16,
) -> Dict[int, Dict[str, float]]:
    """
    TIMIT 孤立発話 (毎回状態リセット + パディングマスク) での層別発火率と
    発話開始から最初のスパイクまでの立ち上がり遅延 (First-Spike Latency) を計測。
    """
    repeat_steps = cfg.frame_repeat_steps
    n_layers = net.n_layers
    device = cfg.device

    neuron_spike_sums = [np.zeros(net.layer_sizes[k], dtype=np.float64) for k in range(n_layers)]
    first_spike_real_ms: List[List[float]] = [[] for _ in range(n_layers)]
    silent_utts = [0 for _ in range(n_layers)]
    total_valid_steps = 0
    total_utts = len(utts_100hz)

    for b_start in range(0, total_utts, batch_size):
        batch = utts_100hz[b_start : b_start + batch_size]
        max_len = max(u.shape[0] for u in batch)
        feat_batch = np.zeros((len(batch), max_len, batch[0].shape[1]), dtype=np.float32)
        mask_batch = np.zeros((len(batch), max_len), dtype=np.float32)

        for i, u in enumerate(batch):
            L = u.shape[0]
            feat_batch[i, :L] = u
            mask_batch[i, :L] = 1.0

        feat_t = torch.from_numpy(feat_batch).to(device)
        mask_t = torch.from_numpy(mask_batch).to(device)

        res = net.forward_batch(
            feat_t,
            mask=mask_t,
            train=False,
            return_spikes=True,
            return_z_bar_bar=False,
        )

        for i, u in enumerate(batch):
            valid_steps = u.shape[0] * repeat_steps
            total_valid_steps += valid_steps
            for k in range(n_layers):
                sp = res[f"spikes_l{k + 1}"][i, :valid_steps]
                neuron_spike_sums[k] += sp.sum(dim=0).cpu().numpy()

                any_sp = (sp.sum(dim=1) > 0).nonzero(as_tuple=False)
                if len(any_sp) == 0:
                    silent_utts[k] += 1
                else:
                    first_step = int(any_sp[0].item())
                    real_ms = (first_step / float(repeat_steps)) * 10.0
                    first_spike_real_ms[k].append(real_ms)

        del res, feat_t, mask_t

    model_sec = total_valid_steps * (cfg.dt / 1000.0)
    real_sec = (total_valid_steps / repeat_steps) * 0.010

    stats = _summarize_layer_spikes(neuron_spike_sums, model_sec, real_sec)
    for k in range(n_layers):
        lats = first_spike_real_ms[k]
        stats[k + 1]["first_spk_mean_ms"] = float(np.mean(lats)) if lats else float("nan")
        stats[k + 1]["silent_utt_pct"] = float(100.0 * silent_utts[k] / max(1, total_utts))
    return stats


def _summarize_layer_spikes(
    neuron_spike_sums: List[np.ndarray],
    model_sec: float,
    real_sec: float,
) -> Dict[int, Dict[str, float]]:
    stats_by_layer: Dict[int, Dict[str, float]] = {}
    for k, sp_sum in enumerate(neuron_spike_sums):
        fr_model = sp_sum / model_sec
        fr_real = sp_sum / real_sec
        stats_by_layer[k + 1] = {
            "mean_model_hz": float(fr_model.mean()),
            "mean_real_hz": float(fr_real.mean()),
            "std_model_hz": float(fr_model.std()),
            "p10_model_hz": float(np.percentile(fr_model, 10)),
            "p50_model_hz": float(np.percentile(fr_model, 50)),
            "p90_model_hz": float(np.percentile(fr_model, 90)),
            "dead_pct": float(100.0 * (sp_sum == 0).mean()),
            "low_lt5hz_pct": float(100.0 * (fr_model < 5.0).mean()),
            "high_gt100hz_pct": float(100.0 * (fr_model > 100.0).mean()),
        }
    return stats_by_layer


def print_fr_table(title: str, layer_stats: Dict[int, Dict[str, float]], include_latency: bool = False) -> None:
    width = 118 if include_latency else 98
    print("\n" + "=" * width)
    print(title)
    print("=" * width)
    if include_latency:
        print(
            f"{'Layer':<6} | {'Model FR':>10} | {'Real FR':>9} | "
            f"{'p10 / p50 / p90 (Hz)':>21} | {'Dead(0Hz)':>9} | {'<5Hz':>6} | {'>100Hz':>6} | "
            f"{'1stSpk(ms)':>10} | {'SilUtt%':>7} | Status"
        )
    else:
        print(
            f"{'Layer':<6} | {'Model FR':>10} | {'Real FR':>9} | "
            f"{'p10 / p50 / p90 (Hz)':>21} | {'Dead(0Hz)':>9} | {'<5Hz':>6} | {'>100Hz':>6} | Status"
        )
    print("-" * width)

    for l_idx, st in layer_stats.items():
        fr = st["mean_model_hz"]
        dead = st["dead_pct"]
        if fr < 5.0 or dead > 30.0:
            status = "[WARN: DYING]"
        elif fr < 12.0 or dead > 10.0:
            status = "[CAUTION: LOW]"
        elif fr > 80.0:
            status = "[HIGH]"
        else:
            status = "[OK]"
        pct_str = f"{st['p10_model_hz']:5.1f} / {st['p50_model_hz']:5.1f} / {st['p90_model_hz']:5.1f}"
        if include_latency:
            lat = st.get("first_spk_mean_ms", float("nan"))
            lat_str = f"{lat:7.1f} ms" if np.isfinite(lat) else "       N/A"
            sil = st.get("silent_utt_pct", 0.0)
            print(
                f"L{l_idx:<5d} | {fr:7.2f} Hz | {st['mean_real_hz']:6.2f} Hz | "
                f"{pct_str:>21} | {dead:8.1f}% | {st['low_lt5hz_pct']:5.1f}% | {st['high_gt100hz_pct']:5.1f}% | "
                f"{lat_str:>10} | {sil:6.1f}% | {status}"
            )
        else:
            print(
                f"L{l_idx:<5d} | {fr:7.2f} Hz | {st['mean_real_hz']:6.2f} Hz | "
                f"{pct_str:>21} | {dead:8.1f}% | {st['low_lt5hz_pct']:5.1f}% | {st['high_gt100hz_pct']:5.1f}% | {status}"
            )
    print("=" * width)


# =============================================================================
# 4. Main
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check firing rate survival in Untrained 6x512 HCP E-prop (Podcast & TIMIT).")
    parser.add_argument("--audio_wav", type=str, required=True, help="Path to podcast_16k.wav")
    parser.add_argument("--timit_dir", type=str, default="", help="Path to TIMIT data directory (e.g. data/processed/timit_v1)")
    parser.add_argument("--timit_split", type=str, default="train", help="TIMIT split to sample (default: train)")
    parser.add_argument("--timit_n_utts", type=int, default=64, help="Number of TIMIT utterances to test (default: 64)")
    parser.add_argument("--base_checkpoint", type=str, required=True, help="Path to existing 3x512 best_model.pt (for base config)")
    parser.add_argument("--hpeprop_dir", type=str, required=True, help="Path to Code/HP_E-prop directory")
    parser.add_argument("--n_layers", type=int, default=6, help="Number of layers to test (default: 6)")
    parser.add_argument("--hidden_size", type=int, default=512, help="Neurons per layer (default: 512)")
    parser.add_argument("--duration_sec", type=float, default=60.0, help="Podcast audio duration in seconds (default: 60.0)")
    parser.add_argument("--tau_mem_min", type=float, default=10.0)
    parser.add_argument("--tau_mem_max", type=float, default=80.0)
    parser.add_argument("--tau_alif_min", type=float, default=100.0)
    parser.add_argument("--tau_alif_max", type=float, default=500.0)
    parser.add_argument("--alif_min", type=float, default=0.50)
    parser.add_argument("--alif_max", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()

    src_cpc = os.path.join(os.path.abspath(args.hpeprop_dir), "src_cpc")
    if src_cpc not in sys.path:
        sys.path.insert(0, src_cpc)
    from model import HPEPropConfig, HPEPropNetwork  # type: ignore

    print(f"=== [1/4] Building Untrained {args.n_layers}x{args.hidden_size} HCP E-prop (device={args.device}) ===")
    ckpt = torch.load(args.base_checkpoint, map_location="cpu", weights_only=False)
    adapted_dict = adapt_config_for_n_layers(
        ckpt["config"],
        n_layers=args.n_layers,
        hidden_size=args.hidden_size,
        tau_mem_min=args.tau_mem_min,
        tau_mem_max=args.tau_mem_max,
        tau_alif_min=args.tau_alif_min,
        tau_alif_max=args.tau_alif_max,
        alif_min=args.alif_min,
        alif_max=args.alif_max,
    )
    cfg = HPEPropConfig.from_dict(adapted_dict, device=args.device)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    net = HPEPropNetwork(cfg).to(args.device)
    net.eval()

    print(f"\n=== [2/4] Checking Podcast Continuous Audio ({args.duration_sec:.0f}s, 20s win + 5s ctx) ===")
    fb_pod = extract_podcast_fbank_100hz(args.audio_wav, duration_sec=args.duration_sec)
    pod_stats = evaluate_podcast_fr(net, cfg, fb_pod, window_sec=20.0, context_sec=5.0)
    print_fr_table(
        f"[Podcast] Untrained {args.n_layers}x{args.hidden_size} Firing Rate (Audio={args.duration_sec:.0f}s, seed={args.seed})",
        pod_stats,
        include_latency=False,
    )

    timit_stats: Optional[Dict[int, Dict[str, float]]] = None
    if args.timit_dir:
        print(f"\n=== [3/4] Checking TIMIT Short Utterances (split={args.timit_split}, n={args.timit_n_utts}) ===")
        utts, loader_desc = load_timit_utterances_100hz(
            timit_dir=args.timit_dir,
            hpeprop_dir=args.hpeprop_dir,
            split=args.timit_split,
            n_utts=args.timit_n_utts,
            seed=args.seed,
        )
        avg_sec = float(np.mean([u.shape[0] * 0.010 for u in utts]))
        print(f"  Loaded {len(utts)} utterances via {loader_desc} | mean duration={avg_sec:.2f}s")
        timit_stats = evaluate_timit_fr(net, cfg, utts, batch_size=16)
        print_fr_table(
            f"[TIMIT ({args.timit_split})] Untrained {args.n_layers}x{args.hidden_size} Firing Rate (n={len(utts)} utts, mean={avg_sec:.2f}s)",
            timit_stats,
            include_latency=True,
        )
    else:
        print("\n=== [3/4] Skipping TIMIT check (--timit_dir not specified) ===")

    if timit_stats is not None:
        print("\n=== [4/4] Side-by-Side Comparison (Podcast vs TIMIT) ===")
        print(f"{'Layer':<6} | {'Podcast FR (Dead%)':>20} | {'TIMIT FR (Dead%)':>20} | {'TIMIT 1stSpk':>12} | {'Diff (TIMIT-Pod)':>16}")
        print("-" * 84)
        for l_idx in range(1, args.n_layers + 1):
            p = pod_stats[l_idx]
            t = timit_stats[l_idx]
            diff = t["mean_model_hz"] - p["mean_model_hz"]
            lat = t["first_spk_mean_ms"]
            lat_s = f"{lat:6.1f} ms" if np.isfinite(lat) else "      N/A"
            print(
                f"L{l_idx:<5d} | {p['mean_model_hz']:6.2f} Hz ({p['dead_pct']:5.1f}%) | "
                f"{t['mean_model_hz']:6.2f} Hz ({t['dead_pct']:5.1f}%) | {lat_s:>12} | {diff:+13.2f} Hz"
            )

    print(f"\n[Done in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
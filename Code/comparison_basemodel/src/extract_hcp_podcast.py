#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract 50 Hz Acoustic (TIMIT-identical fbank) and HCP E-prop (Trained & Untrained)
Layer-wise Representations from The "Podcast" Audio (16 kHz).

- Uses exact TIMIT fbank preprocessing (`preprocess_timit.py` specification):
  40 log-mel + 1 log-energy + delta + delta-delta (123 dim, 100 Hz, winlen=25ms, winstep=10ms, Hamming, preemph=0.97).
- Runs HCP E-prop in batched sliding windows (e.g. 20s core + 5s left warm-up context)
  with `frame_pool=mean` on `z_bar_bar`, then downsamples 100 Hz -> 50 Hz by 2-frame mean
  to match ECoG (90,000 frames @ 50 Hz) and SSL baselines (Wav2Vec2 / HuBERT / WavLM).

Outputs (in --out_dir):
  - fbank_50hz.h5                (dataset: layer_00 -> (90000, 123))
  - <model_name>_50hz.h5         (datasets: layer_01..layer_L, layer_all -> (90000, D))
  - <model_name>_untrained_50hz.h5  (if --also_untrained is set)
  - <model_name>_extract_meta.json  (firing rates, normalization stats, timings)

Usage:
    python3 extract_hcp_podcast.py \
        --audio_wav /path/to/podcast_ecog_50hz/podcast_16k.wav \
        --checkpoint /path/to/best_model.pt \
        --hpeprop_dir /path/to/Code/HP_E-prop \
        --out_dir /path/to/features_50hz \
        --model_name hcp_3L512 \
        --also_untrained
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
from python_speech_features import delta, fbank
from scipy.io import wavfile


def extract_timit_identical_fbank_100hz(
    wav_path: str,
    target_frames_100hz: int,
    norm_mode: str = "podcast",
    timit_stats_path: Optional[str] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    `preprocess_timit.py` と完全同一の 123 次元 log-mel fbank を 100 Hz で抽出し、
    target_frames_100hz (通常 180,000) に揃えて返す。
    """
    fs, wav = wavfile.read(wav_path)
    if int(fs) != 16000:
        raise ValueError(f"Expected 16000 Hz WAV, got {fs} Hz: {wav_path}")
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
    fb_123 = np.concatenate([log_fbank_41, fb_d1, fb_d2], axis=1).astype(np.float32)

    orig_frames = int(fb_123.shape[0])
    if orig_frames < target_frames_100hz:
        pad_n = target_frames_100hz - orig_frames
        fb_123 = np.pad(fb_123, ((0, pad_n), (0, 0)), mode="edge")
    elif orig_frames > target_frames_100hz:
        fb_123 = fb_123[:target_frames_100hz]

    raw_mean = fb_123.mean(axis=0).astype(np.float32)
    raw_std = np.maximum(fb_123.std(axis=0), 1e-10).astype(np.float32)

    if norm_mode == "timit":
        if not timit_stats_path or not os.path.isfile(timit_stats_path):
            raise FileNotFoundError(
                f"--norm_mode timit requires valid --timit_stats (train_norm_stats.npz), got: {timit_stats_path}"
            )
        stats = np.load(timit_stats_path)
        mean = stats["fbank_mean"].astype(np.float32)
        std = np.maximum(stats["fbank_std"].astype(np.float32), 1e-10)
        fb_norm = ((fb_123 - mean) / std).astype(np.float32)
    elif norm_mode == "podcast":
        fb_norm = ((fb_123 - raw_mean) / raw_std).astype(np.float32)
    else:
        raise ValueError(f"Unsupported norm_mode: {norm_mode}")

    info = {
        "orig_frames_100hz": orig_frames,
        "aligned_frames_100hz": int(fb_norm.shape[0]),
        "norm_mode": norm_mode,
        "timit_stats_path": timit_stats_path if norm_mode == "timit" else None,
        "post_norm_mean_abs_max": float(np.max(np.abs(fb_norm.mean(axis=0)))),
        "post_norm_std_mean": float(fb_norm.std(axis=0).mean()),
    }
    return fb_norm, info


def load_hcp_model(
    checkpoint_path: str,
    hpeprop_dir: str,
    device: str,
    untrained: bool = False,
    seed: int = 42,
):
    src_cpc = os.path.join(os.path.abspath(hpeprop_dir), "src_cpc")
    if src_cpc not in sys.path:
        sys.path.insert(0, src_cpc)

    from model import HPEPropConfig, HPEPropNetwork  # type: ignore

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "config" not in ckpt:
        raise KeyError(f"'config' key not found in checkpoint: {checkpoint_path}")

    cfg = HPEPropConfig.from_dict(ckpt["config"], device=device)

    if untrained:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        net = HPEPropNetwork(cfg).to(device)
    else:
        net = HPEPropNetwork(cfg).to(device)
        state_key = "model_state_dict" if "model_state_dict" in ckpt else "state_dict"
        net.load_state_dict(ckpt[state_key])

    net.eval()
    return net, cfg, ckpt.get("epoch", None)


@torch.no_grad()
def extract_hcp_50hz(
    net,
    cfg,
    fbank_100hz: np.ndarray,
    window_sec: float = 20.0,
    context_sec: float = 5.0,
    batch_size: int = 8,
    save_spikes: bool = False,
) -> Tuple[Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]], Dict[str, Any]]:
    """
    100 Hz fbank (T_100, 123) をスライディングウィンドウで HCP E-prop に通し、
    frame_pool=mean の z_bar_bar を 50 Hz (T_100 // 2, D) へ変換して返す。
    """
    t0 = time.time()
    n_frames_100 = int(fbank_100hz.shape[0])
    assert n_frames_100 % 2 == 0, f"Expected even 100 Hz frame count, got {n_frames_100}"
    n_frames_50 = n_frames_100 // 2

    core_100 = int(round(window_sec * 100))
    if core_100 % 2 != 0:
        core_100 += 1
    ctx_100 = int(round(context_sec * 100))
    repeat_steps = cfg.frame_repeat_steps
    n_layers = net.n_layers
    device = cfg.device

    # ウィンドウ開始・終了位置リスト (100 Hz インデックス)
    windows: List[Tuple[int, int]] = []
    for s in range(0, n_frames_100, core_100):
        e = min(s + core_100, n_frames_100)
        windows.append((s, e))

    z_out_50 = {
        f"layer_{k + 1:02d}": np.empty((n_frames_50, net.layer_sizes[k]), dtype=np.float32)
        for k in range(n_layers)
    }
    spk_out_50 = (
        {
            f"layer_{k + 1:02d}": np.empty((n_frames_50, net.layer_sizes[k]), dtype=np.float32)
            for k in range(n_layers)
        }
        if save_spikes
        else None
    )

    spike_sums = [0.0 for _ in range(n_layers)]
    total_core_steps = 0

    for b_start in range(0, len(windows), batch_size):
        batch_wins = windows[b_start : b_start + batch_size]
        max_len = max((e - s) + ctx_100 for s, e in batch_wins)
        feat_batch = np.zeros((len(batch_wins), max_len, fbank_100hz.shape[1]), dtype=np.float32)
        mask_batch = np.zeros((len(batch_wins), max_len), dtype=np.float32)

        for i, (s, e) in enumerate(batch_wins):
            win_len = e - s
            # 左コンテキスト (先頭は 0 パディング)
            ctx_src_start = max(0, s - ctx_100)
            ctx_actual = s - ctx_src_start
            ctx_dst_start = ctx_100 - ctx_actual
            if ctx_actual > 0:
                feat_batch[i, ctx_dst_start:ctx_100] = fbank_100hz[ctx_src_start:s]
                mask_batch[i, ctx_dst_start:ctx_100] = 1.0
            feat_batch[i, ctx_100 : ctx_100 + win_len] = fbank_100hz[s:e]
            mask_batch[i, ctx_100 : ctx_100 + win_len] = 1.0

        feat_t = torch.from_numpy(feat_batch).to(device, non_blocking=True)
        mask_t = torch.from_numpy(mask_batch).to(device, non_blocking=True)

        res = net.forward_batch(
            feat_t,
            mask=mask_t,
            train=False,
            return_spikes=True,
            return_z_bar_bar=True,
        )

        for i, (s, e) in enumerate(batch_wins):
            win_len_100 = e - s
            s50, e50 = s // 2, e // 2
            step_start = ctx_100 * repeat_steps
            step_end = (ctx_100 + win_len_100) * repeat_steps
            total_core_steps += (step_end - step_start)

            for k in range(n_layers):
                lname = f"layer_{k + 1:02d}"
                # z_bar_bar: (win_len_100 * repeat_steps, D) -> frame_pool=mean (100Hz) -> 2-frame mean (50Hz)
                zb = res[f"z_bar_bar_l{k + 1}"][i, step_start:step_end]  # (win_len_100*R, D)
                zb_100 = zb.view(win_len_100, repeat_steps, -1).mean(dim=1)  # (win_len_100, D)
                zb_50 = zb_100.view(win_len_100 // 2, 2, -1).mean(dim=1)     # (win_len_50, D)
                z_out_50[lname][s50:e50] = zb_50.cpu().numpy()

                sp = res[f"spikes_l{k + 1}"][i, step_start:step_end]
                spike_sums[k] += float(sp.sum().item())
                if spk_out_50 is not None:
                    # 20 ms (2 * repeat_steps ステップ) あたりのスパイク数
                    sp_50 = sp.view(win_len_100 // 2, 2 * repeat_steps, -1).sum(dim=1)
                    spk_out_50[lname][s50:e50] = sp_50.cpu().numpy()

        del res, feat_t, mask_t
        if (b_start // batch_size + 1) % 3 == 0 or (b_start + batch_size) >= len(windows):
            done_w = min(b_start + batch_size, len(windows))
            print(f"    windows {done_w:03d}/{len(windows):03d} ({time.time() - t0:.1f}s)")

    # 全層連結 (layer_all) も追加
    z_out_50["layer_all"] = np.concatenate(
        [z_out_50[f"layer_{k + 1:02d}"] for k in range(n_layers)], axis=1
    )

    fr_stats = {}
    for k in range(n_layers):
        fr_hz = (spike_sums[k] / (total_core_steps * net.layer_sizes[k])) * (1000.0 / cfg.dt)
        fr_stats[f"fr_l{k + 1}_hz"] = float(fr_hz)

    meta = {
        "n_layers": n_layers,
        "layer_sizes": list(net.layer_sizes),
        "n_frames_50hz": n_frames_50,
        "window_sec": window_sec,
        "context_sec": context_sec,
        "frame_pool": "mean",
        "extract_sec": float(time.time() - t0),
        "firing_rates_hz": fr_stats,
    }
    return z_out_50, spk_out_50, meta


def save_h5_layers(
    h5_path: str,
    layers_dict: Dict[str, np.ndarray],
    attrs: Dict[str, Any],
    save_fp16: bool = True,
) -> None:
    os.makedirs(os.path.dirname(h5_path), exist_ok=True)
    dtype = np.float16 if save_fp16 else np.float32
    with h5py.File(h5_path, "w") as f:
        for k, v in attrs.items():
            if v is None:
                f.attrs[k] = ""
            elif isinstance(v, (dict, list, tuple)):
                f.attrs[k] = json.dumps(v, ensure_ascii=False)
            elif isinstance(v, (bool, int, float, str, np.number, np.bool_)):
                f.attrs[k] = v
            else:
                f.attrs[k] = str(v)
        for name, arr in layers_dict.items():
            f.create_dataset(name, data=arr.astype(dtype), compression=None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract 50 Hz fbank & HCP E-prop features for Podcast ECoG.")
    parser.add_argument("--audio_wav", type=str, required=True, help="Path to 16 kHz mono podcast_16k.wav")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to HCP E-prop best_model.pt")
    parser.add_argument("--hpeprop_dir", type=str, required=True, help="Path to Code/HP_E-prop directory")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for .h5 feature files")
    parser.add_argument("--model_name", type=str, default="hcp_3L512", help="Prefix for saved HDF5 files")
    parser.add_argument("--target_frames_50hz", type=int, default=90000, help="Target 50 Hz frame count (default: 90000)")
    parser.add_argument("--norm_mode", type=str, default="podcast", choices=["podcast", "timit"],
                        help="fbank Z-score mode: 'podcast' (full-recording CMVN) or 'timit' (train_norm_stats.npz)")
    parser.add_argument("--timit_stats", type=str, default="", help="Path to timit_v1/train_norm_stats.npz (used if norm_mode=timit)")
    parser.add_argument("--window_sec", type=float, default=20.0, help="Core window length in seconds (default: 20.0)")
    parser.add_argument("--context_sec", type=float, default=5.0, help="Left warm-up context in seconds (default: 5.0)")
    parser.add_argument("--batch_size", type=int, default=8, help="Number of windows per GPU batch (default: 8)")
    parser.add_argument("--also_untrained", action="store_true", help="Also extract Untrained HCP E-prop baseline")
    parser.add_argument("--save_spikes", action="store_true", help="Also save 50 Hz binned spike counts for Phase 2")
    parser.add_argument("--fp32", action="store_true", help="Save HDF5 in float32 instead of float16")
    parser.add_argument("--seed", type=int, default=42, help="Seed for untrained initialization")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    save_fp16 = not args.fp32
    target_frames_100hz = args.target_frames_50hz * 2

    print("=== [1/3] Extracting TIMIT-identical 123-dim fbank (100 Hz -> 50 Hz) ===")
    timit_stats = args.timit_stats or None
    fb_100, fb_info = extract_timit_identical_fbank_100hz(
        wav_path=args.audio_wav,
        target_frames_100hz=target_frames_100hz,
        norm_mode=args.norm_mode,
        timit_stats_path=timit_stats,
    )
    fb_50 = fb_100.reshape(args.target_frames_50hz, 2, -1).mean(axis=1).astype(np.float32)
    fbank_h5 = os.path.join(args.out_dir, "fbank_50hz.h5")
    save_h5_layers(
        fbank_h5,
        {"layer_00": fb_50},
        attrs={"model_name": "fbank", "sfreq_hz": 50.0, **fb_info},
        save_fp16=save_fp16,
    )
    print(f"  Saved fbank: {fbank_h5} | shape={fb_50.shape} | norm={args.norm_mode}")

    print(f"\n=== [2/3] Extracting Trained HCP E-prop ({args.model_name}) at 50 Hz ===")
    net_tr, cfg, ckpt_ep = load_hcp_model(
        args.checkpoint, args.hpeprop_dir, device=args.device, untrained=False
    )
    z_tr, spk_tr, meta_tr = extract_hcp_50hz(
        net_tr, cfg, fb_100,
        window_sec=args.window_sec,
        context_sec=args.context_sec,
        batch_size=args.batch_size,
        save_spikes=args.save_spikes,
    )
    tr_h5 = os.path.join(args.out_dir, f"{args.model_name}_50hz.h5")
    save_h5_layers(
        tr_h5,
        z_tr,
        attrs={"model_name": args.model_name, "untrained": False, "checkpoint": os.path.abspath(args.checkpoint),
               "checkpoint_epoch": str(ckpt_ep), "sfreq_hz": 50.0, **meta_tr},
        save_fp16=save_fp16,
    )
    print(f"  Saved Trained: {tr_h5} | FR={meta_tr['firing_rates_hz']}")
    if args.save_spikes and spk_tr is not None:
        spk_h5 = os.path.join(args.out_dir, f"{args.model_name}_spikes_50hz.h5")
        save_h5_layers(spk_h5, spk_tr, attrs={"model_name": f"{args.model_name}_spikes", "sfreq_hz": 50.0}, save_fp16=save_fp16)
        print(f"  Saved Trained Spikes: {spk_h5}")
    del net_tr, z_tr, spk_tr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta_unt = None
    if args.also_untrained:
        print(f"\n=== [3/3] Extracting Untrained HCP E-prop ({args.model_name}_untrained) at 50 Hz ===")
        net_unt, cfg_unt, _ = load_hcp_model(
            args.checkpoint, args.hpeprop_dir, device=args.device, untrained=True, seed=args.seed
        )
        z_unt, spk_unt, meta_unt = extract_hcp_50hz(
            net_unt, cfg_unt, fb_100,
            window_sec=args.window_sec,
            context_sec=args.context_sec,
            batch_size=args.batch_size,
            save_spikes=args.save_spikes,
        )
        unt_h5 = os.path.join(args.out_dir, f"{args.model_name}_untrained_50hz.h5")
        save_h5_layers(
            unt_h5,
            z_unt,
            attrs={"model_name": f"{args.model_name}_untrained", "untrained": True,
                   "checkpoint": os.path.abspath(args.checkpoint), "sfreq_hz": 50.0, **meta_unt},
            save_fp16=save_fp16,
        )
        print(f"  Saved Untrained: {unt_h5} | FR={meta_unt['firing_rates_hz']}")
        if args.save_spikes and spk_unt is not None:
            spk_unt_h5 = os.path.join(args.out_dir, f"{args.model_name}_untrained_spikes_50hz.h5")
            save_h5_layers(spk_unt_h5, spk_unt, attrs={"model_name": f"{args.model_name}_untrained_spikes", "sfreq_hz": 50.0}, save_fp16=save_fp16)

    meta_all = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "audio_wav": os.path.abspath(args.audio_wav),
        "checkpoint": os.path.abspath(args.checkpoint),
        "fbank_info": fb_info,
        "trained": meta_tr,
        "untrained": meta_unt,
    }
    meta_path = os.path.join(args.out_dir, f"{args.model_name}_extract_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_all, f, indent=2, ensure_ascii=False)
    print(f"\n[Done] Metadata saved to: {os.path.abspath(meta_path)}")


if __name__ == "__main__":
    main()
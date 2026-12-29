#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract 50 Hz layer-wise representations of Podcast audio from a trained
(and optionally untrained) BiLSNNCTCNetwork model, using the exact same
123-dim fbank preprocessing as `extract_hcp_podcast.py` and symmetric
left+right context windows (default: 20s core + 5s left + 5s right) so both
forward and backward LSNN cells receive full warm-up context.

Usage:
    python3 Code/comparison_basemodel/src/extract_bilsnn_podcast.py \
        --audio_wav Code/comparison_basemodel/data/processed/podcast_ecog_50hz/podcast_16k.wav \
        --checkpoint Code/comparison_basemodel/runs/bilsnn_ctc_3L800_timit_60ep/best_model.pt \
        --out_dir Code/comparison_basemodel/data/processed/features_50hz \
        --model_name bilsnn_ctc_3L800_timit_60ep \
        --also_untrained \
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from extract_hcp_podcast import extract_timit_identical_fbank_100hz, save_h5_layers  # type: ignore
from train_supervised_eprop_ctc import BiLSNNCTCNetwork, BiLSNNConfig  # type: ignore


def load_bilsnn_model(
    checkpoint_path: str,
    device: str,
    untrained: bool = False,
    seed: int = 42,
) -> Tuple[BiLSNNCTCNetwork, BiLSNNConfig, Any]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = BiLSNNConfig.from_dict(ckpt["config"])

    if untrained:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = BiLSNNCTCNetwork(cfg).to(device)
    else:
        model = BiLSNNCTCNetwork(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

    model.eval()
    return model, cfg, ckpt.get("epoch", None)


@torch.no_grad()
def extract_bilsnn_50hz(
    model: BiLSNNCTCNetwork,
    cfg: BiLSNNConfig,
    fbank_100hz: np.ndarray,
    window_sec: float = 20.0,
    context_sec: float = 5.0,
    batch_size: int = 8,
    device: str = "cuda",
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    t0 = time.time()
    n_frames_100 = int(fbank_100hz.shape[0])
    assert n_frames_100 % 2 == 0, f"Expected even 100 Hz frame count, got {n_frames_100}"
    n_frames_50 = n_frames_100 // 2

    core_100 = int(round(window_sec * 100))
    if core_100 % 2 != 0:
        core_100 += 1
    ctx_100 = int(round(context_sec * 100))
    right_ctx_100 = ctx_100 if cfg.bidirectional else 0

    windows: List[Tuple[int, int]] = []
    for s in range(0, n_frames_100, core_100):
        e = min(s + core_100, n_frames_100)
        windows.append((s, e))

    out_50 = {
        f"layer_{k + 1:02d}": np.empty((n_frames_50, cfg.layer_out_dim), dtype=np.float32)
        for k in range(cfg.n_layers)
    }

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    fr_accum = [0.0 for _ in range(cfg.n_layers)]
    n_batches = 0

    for b_start in range(0, len(windows), batch_size):
        batch_wins = windows[b_start : b_start + batch_size]
        win_spans: List[Tuple[int, int, int, int]] = []  # (src_start, src_end, core_offset, core_len)
        max_len = 0
        for s, e in batch_wins:
            src_s = max(0, s - ctx_100)
            src_e = min(n_frames_100, e + right_ctx_100)
            core_off = s - src_s
            core_len = e - s
            win_spans.append((src_s, src_e, core_off, core_len))
            max_len = max(max_len, src_e - src_s)

        feat_batch = np.zeros((len(batch_wins), max_len, fbank_100hz.shape[1]), dtype=np.float32)
        mask_batch = np.zeros((len(batch_wins), max_len), dtype=np.float32)

        for i, (src_s, src_e, _, _) in enumerate(win_spans):
            seg_len = src_e - src_s
            feat_batch[i, :seg_len] = fbank_100hz[src_s:src_e]
            mask_batch[i, :seg_len] = 1.0

        feat_t = torch.from_numpy(feat_batch).to(dev, non_blocking=True)
        mask_t = torch.from_numpy(mask_batch).to(dev, non_blocking=True)

        layer_feats_100, fr_b = model.extract_layer_features(feat_t, mask_t)
        n_batches += 1
        for k in range(cfg.n_layers):
            fr_accum[k] += fr_b[k]
            h_np = layer_feats_100[k].cpu().numpy()
            lname = f"layer_{k + 1:02d}"
            for i, ((s, e), (_, _, core_off, core_len)) in enumerate(zip(batch_wins, win_spans)):
                s50, e50 = s // 2, e // 2
                core_100_feat = h_np[i, core_off : core_off + core_len]
                core_50_feat = core_100_feat.reshape(core_len // 2, 2, cfg.layer_out_dim).mean(axis=1)
                out_50[lname][s50:e50] = core_50_feat

        del feat_t, mask_t, layer_feats_100
        if (b_start // batch_size + 1) % 3 == 0 or (b_start + batch_size) >= len(windows):
            done_w = min(b_start + batch_size, len(windows))
            print(f"    windows {done_w:03d}/{len(windows):03d} ({time.time() - t0:.1f}s)")

    out_50["layer_all"] = np.concatenate(
        [out_50[f"layer_{k + 1:02d}"] for k in range(cfg.n_layers)], axis=1
    )

    fr_stats = {f"fr_l{k + 1}_hz": fr_accum[k] / max(1, n_batches) for k in range(cfg.n_layers)}
    meta = {
        "n_layers": cfg.n_layers,
        "layer_out_dim": cfg.layer_out_dim,
        "bidirectional": cfg.bidirectional,
        "n_frames_50hz": n_frames_50,
        "window_sec": window_sec,
        "context_sec": context_sec,
        "right_context_sec": context_sec if cfg.bidirectional else 0.0,
        "firing_rates_hz": fr_stats,
        "extract_sec": float(time.time() - t0),
    }
    return out_50, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract 50 Hz Podcast features from BiLSNNCTCNetwork.")
    parser.add_argument("--audio_wav", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="bilsnn_ctc_3L800_timit_60ep")
    parser.add_argument("--target_frames_50hz", type=int, default=90000)
    parser.add_argument("--norm_mode", type=str, default="podcast", choices=["podcast", "timit"])
    parser.add_argument("--timit_stats", type=str, default="")
    parser.add_argument("--window_sec", type=float, default=20.0)
    parser.add_argument("--context_sec", type=float, default=5.0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--also_untrained", action="store_true")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    save_fp16 = not args.fp32

    print("=== [1/3] Extracting TIMIT-identical 123-dim fbank (100 Hz) ===")
    fb_100, fb_info = extract_timit_identical_fbank_100hz(
        wav_path=args.audio_wav,
        target_frames_100hz=args.target_frames_50hz * 2,
        norm_mode=args.norm_mode,
        timit_stats_path=args.timit_stats or None,
    )

    print(f"\n=== [2/3] Extracting Trained BiLSNN ({args.model_name}) at 50 Hz ===")
    model_tr, cfg, ckpt_ep = load_bilsnn_model(args.checkpoint, args.device, untrained=False)
    feats_tr, meta_tr = extract_bilsnn_50hz(
        model_tr, cfg, fb_100,
        window_sec=args.window_sec, context_sec=args.context_sec,
        batch_size=args.batch_size, device=args.device,
    )
    tr_h5 = os.path.join(args.out_dir, f"{args.model_name}_50hz.h5")
    save_h5_layers(
        tr_h5,
        feats_tr,
        attrs={
            "model_name": args.model_name, "untrained": False,
            "checkpoint": os.path.abspath(args.checkpoint),
            "checkpoint_epoch": str(ckpt_ep), "sfreq_hz": 50.0, **meta_tr,
        },
        save_fp16=save_fp16,
    )
    print(f"  Saved Trained: {tr_h5} | FR={meta_tr['firing_rates_hz']}")
    del model_tr, feats_tr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta_unt = None
    if args.also_untrained:
        print(f"\n=== [3/3] Extracting Untrained BiLSNN ({args.model_name}_untrained) at 50 Hz ===")
        model_unt, cfg_unt, _ = load_bilsnn_model(args.checkpoint, args.device, untrained=True, seed=args.seed)
        feats_unt, meta_unt = extract_bilsnn_50hz(
            model_unt, cfg_unt, fb_100,
            window_sec=args.window_sec, context_sec=args.context_sec,
            batch_size=args.batch_size, device=args.device,
        )
        unt_h5 = os.path.join(args.out_dir, f"{args.model_name}_untrained_50hz.h5")
        save_h5_layers(
            unt_h5,
            feats_unt,
            attrs={
                "model_name": f"{args.model_name}_untrained", "untrained": True,
                "checkpoint": os.path.abspath(args.checkpoint), "sfreq_hz": 50.0, **meta_unt,
            },
            save_fp16=save_fp16,
        )
        print(f"  Saved Untrained: {unt_h5} | FR={meta_unt['firing_rates_hz']}")

    meta_path = os.path.join(args.out_dir, f"{args.model_name}_extract_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "checkpoint": os.path.abspath(args.checkpoint),
                "fbank_info": fb_info,
                "trained": meta_tr,
                "untrained": meta_unt,
            },
            f, indent=2, ensure_ascii=False,
        )
    print(f"\n[Done] Metadata saved to: {os.path.abspath(meta_path)}")


if __name__ == "__main__":
    main()
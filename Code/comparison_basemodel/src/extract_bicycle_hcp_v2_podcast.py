#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract 50 Hz Podcast representations from a trained (and optionally untrained)
BiCycleHCPv2Network using audio-only input (discrete ports free) with active
Thalamic Gate, Unified Top-Down Feedback, and Error Circulation.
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
from train_bicycle_hcp_v2 import BiCycleHCPv2Config, BiCycleHCPv2Network  # type: ignore


def load_bicycle_v2_model(
    checkpoint_path: str,
    device: str,
    untrained: bool = False,
    seed: int = 42,
) -> Tuple[BiCycleHCPv2Network, BiCycleHCPv2Config, Any]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = BiCycleHCPv2Config.from_dict(ckpt["config"])

    if untrained:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = BiCycleHCPv2Network(cfg).to(device)
    else:
        model = BiCycleHCPv2Network(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

    model.eval()
    return model, cfg, ckpt.get("epoch", None)


@torch.no_grad()
def extract_bicycle_v2_50hz(
    model: BiCycleHCPv2Network,
    cfg: BiCycleHCPv2Config,
    fbank_100hz: np.ndarray,
    window_sec: float = 20.0,
    context_sec: float = 5.0,
    batch_size: int = 8,
    device: str = "cuda",
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    t0 = time.time()
    n_frames_100 = int(fbank_100hz.shape[0])
    assert n_frames_100 % 2 == 0
    n_frames_50 = n_frames_100 // 2

    core_100 = int(round(window_sec * 100))
    if core_100 % 2 != 0:
        core_100 += 1
    ctx_100 = int(round(context_sec * 100))

    windows: List[Tuple[int, int]] = []
    for s in range(0, n_frames_100, core_100):
        e = min(s + core_100, n_frames_100)
        windows.append((s, e))

    out_50 = {
        f"layer_{k + 1:02d}": np.empty((n_frames_50, cfg.n_hidden), dtype=np.float32)
        for k in range(cfg.n_layers)
    }

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    fr_accum = [0.0 for _ in range(cfg.n_layers)]
    n_batches = 0

    for b_start in range(0, len(windows), batch_size):
        batch_wins = windows[b_start : b_start + batch_size]
        max_len = max((e - s) + ctx_100 for s, e in batch_wins)
        feat_batch = np.zeros((len(batch_wins), max_len, fbank_100hz.shape[1]), dtype=np.float32)
        mask_batch = np.zeros((len(batch_wins), max_len), dtype=np.float32)

        for i, (s, e) in enumerate(batch_wins):
            win_len = e - s
            ctx_src_start = max(0, s - ctx_100)
            ctx_actual = s - ctx_src_start
            ctx_dst_start = ctx_100 - ctx_actual
            if ctx_actual > 0:
                feat_batch[i, ctx_dst_start:ctx_100] = fbank_100hz[ctx_src_start:s]
            feat_batch[i, ctx_100 : ctx_100 + win_len] = fbank_100hz[s:e]
            mask_batch[i, ctx_dst_start : ctx_100 + win_len] = 1.0

        feat_t = torch.from_numpy(feat_batch).to(dev, non_blocking=True)
        mask_t = torch.from_numpy(mask_batch).to(dev, non_blocking=True)

        dyn = model.forward_dynamics(
            audio_features=feat_t,
            phoneme_onehot=None,
            word_ids=None,
            mask_f=mask_t,
            save_for_eprop=False,
        )
        h_list: List[torch.Tensor] = dyn["h_100"]  # type: ignore
        fr_b: List[float] = dyn["fr_hz"]           # type: ignore
        n_batches += 1
        for k in range(cfg.n_layers):
            fr_accum[k] += fr_b[k]
            h_np = h_list[k].cpu().numpy()
            lname = f"layer_{k + 1:02d}"
            for i, (s, e) in enumerate(batch_wins):
                win_len_100 = e - s
                s50, e50 = s // 2, e // 2
                core_100_feat = h_np[i, ctx_100 : ctx_100 + win_len_100]
                core_50_feat = core_100_feat.reshape(win_len_100 // 2, 2, cfg.n_hidden).mean(axis=1)
                out_50[lname][s50:e50] = core_50_feat

        del feat_t, mask_t, dyn, h_list
        if (b_start // batch_size + 1) % 3 == 0 or (b_start + batch_size) >= len(windows):
            done_w = min(b_start + batch_size, len(windows))
            print(f"    windows {done_w:03d}/{len(windows):03d} ({time.time() - t0:.1f}s)")

    out_50["layer_all"] = np.concatenate(
        [out_50[f"layer_{k + 1:02d}"] for k in range(cfg.n_layers)], axis=1
    )

    fr_stats = {f"fr_l{k + 1}_hz": fr_accum[k] / max(1, n_batches) for k in range(cfg.n_layers)}
    meta = {
        "n_layers": cfg.n_layers,
        "n_hidden": cfg.n_hidden,
        "fb_gain": cfg.fb_gain,
        "err_beta": cfg.err_beta,
        "use_thalamic_gate": cfg.use_thalamic_gate,
        "l1_cpc_target": cfg.l1_cpc_target,
        "use_unified_fb_cpc": cfg.use_unified_fb_cpc,
        "symmetric_align": cfg.symmetric_align,
        "n_frames_50hz": n_frames_50,
        "window_sec": window_sec,
        "context_sec": context_sec,
        "firing_rates_hz": fr_stats,
        "extract_sec": float(time.time() - t0),
    }
    return out_50, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract 50 Hz Podcast features from BiCycleHCPv2Network.")
    parser.add_argument("--audio_wav", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="bicycle_hcp_v2_3L512_timit_20ep")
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

    print(f"\n=== [2/3] Extracting Trained BiCycle-HCP v2 ({args.model_name}) at 50 Hz ===")
    model_tr, cfg, ckpt_ep = load_bicycle_v2_model(args.checkpoint, args.device, untrained=False)
    feats_tr, meta_tr = extract_bicycle_v2_50hz(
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
        print(f"\n=== [3/3] Extracting Untrained BiCycle-HCP v2 ({args.model_name}_untrained) at 50 Hz ===")
        model_unt, cfg_unt, _ = load_bicycle_v2_model(args.checkpoint, args.device, untrained=True, seed=args.seed)
        feats_unt, meta_unt = extract_bicycle_v2_50hz(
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
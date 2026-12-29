#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract 50 Hz layer-wise representations of Podcast audio from a trained
(and optionally untrained) GRUCPCModel, using the exact same 123-dim fbank
preprocessing and 20s-core / 5s-left-context protocol as `extract_hcp_podcast.py`.

Saves `layer_01`..`layer_0L` AND `layer_all` for direct apples-to-apples
comparison with HCP E-prop 3L512.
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
from train_gru_cpc import GRUCPCConfig, GRUCPCModel  # type: ignore


def load_gru_cpc_model(
    checkpoint_path: str,
    device: str,
    untrained: bool = False,
    seed: int = 42,
) -> Tuple[GRUCPCModel, GRUCPCConfig, Any]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = GRUCPCConfig.from_dict(ckpt["config"])

    if untrained:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = GRUCPCModel(cfg).to(device)
    else:
        model = GRUCPCModel(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

    model.eval()
    return model, cfg, ckpt.get("epoch", None)


@torch.no_grad()
def extract_gru_cpc_50hz(
    model: GRUCPCModel,
    cfg: GRUCPCConfig,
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
        f"layer_{k + 1:02d}": np.empty((n_frames_50, cfg.d_model), dtype=np.float32)
        for k in range(cfg.n_layers)
    }

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

    for b_start in range(0, len(windows), batch_size):
        batch_wins = windows[b_start : b_start + batch_size]
        max_len = max((e - s) + ctx_100 for s, e in batch_wins)
        feat_batch = np.zeros((len(batch_wins), max_len, fbank_100hz.shape[1]), dtype=np.float32)

        for i, (s, e) in enumerate(batch_wins):
            win_len = e - s
            ctx_src_start = max(0, s - ctx_100)
            ctx_actual = s - ctx_src_start
            ctx_dst_start = ctx_100 - ctx_actual
            if ctx_actual > 0:
                feat_batch[i, ctx_dst_start:ctx_100] = fbank_100hz[ctx_src_start:s]
            feat_batch[i, ctx_100 : ctx_100 + win_len] = fbank_100hz[s:e]

        feat_t = torch.from_numpy(feat_batch).to(dev, non_blocking=True)
        _, layer_outs = model.encode(feat_t)

        for k, h_k in enumerate(layer_outs):
            h_np = h_k.cpu().numpy()
            lname = f"layer_{k + 1:02d}"
            for i, (s, e) in enumerate(batch_wins):
                win_len_100 = e - s
                s50, e50 = s // 2, e // 2
                core_100_feat = h_np[i, ctx_100 : ctx_100 + win_len_100]
                core_50_feat = core_100_feat.reshape(win_len_100 // 2, 2, cfg.d_model).mean(axis=1)
                out_50[lname][s50:e50] = core_50_feat

    out_50["layer_all"] = np.concatenate(
        [out_50[f"layer_{k + 1:02d}"] for k in range(cfg.n_layers)], axis=1
    )

    meta = {
        "n_layers": cfg.n_layers,
        "d_model": cfg.d_model,
        "encoder_params": model.count_encoder_params(),
        "window_sec": window_sec,
        "context_sec": context_sec,
        "elapsed_sec": time.time() - t0,
    }
    return out_50, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract 50 Hz Podcast features from GRUCPCModel.")
    parser.add_argument("--audio_wav", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="gru_cpc_3L512_timit_30ep")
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

    print(f"\n=== [2/3] Extracting Trained GRU-CPC ({args.model_name}) at 50 Hz ===")
    model_tr, cfg, ckpt_ep = load_gru_cpc_model(args.checkpoint, args.device, untrained=False)
    feats_tr, meta_tr = extract_gru_cpc_50hz(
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
    print(f"  Saved Trained: {tr_h5} ({meta_tr['elapsed_sec']:.1f}s)")
    del model_tr, feats_tr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta_unt = None
    if args.also_untrained:
        print(f"\n=== [3/3] Extracting Untrained GRU-CPC ({args.model_name}_untrained) at 50 Hz ===")
        model_unt, cfg_unt, _ = load_gru_cpc_model(args.checkpoint, args.device, untrained=True, seed=args.seed)
        feats_unt, meta_unt = extract_gru_cpc_50hz(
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
        print(f"  Saved Untrained: {unt_h5} ({meta_unt['elapsed_sec']:.1f}s)")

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
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract 50 Hz All-Layer Hidden States from Public Speech SSL Baselines on The "Podcast" Audio.

Supported models (--models):
  - wav2vec2       : facebook/wav2vec2-base
  - hubert         : facebook/hubert-base-ls960
  - wavlm          : microsoft/wavlm-base-plus
  - hubert_phoneme : Peacockery/hubert-base-phoneme-en

Each model is evaluated on 16 kHz mono audio using sliding windows
(default: 20s core + 5s left context + 5s right context = 30s window),
discarding the context margins to avoid edge artifacts while maintaining
exact 50 Hz alignment (90,000 frames for 1800.00s).

Saves one HDF5 file per model: <out_dir>/<model_key>_50hz.h5
  datasets: layer_00 (CNN feature projection), layer_01 .. layer_12 (Transformer layers)
  shape: (90000, 768) float16 (or float32 with --fp32)

Usage:
    python3 extract_ssl_podcast.py \
        --audio_path /path/to/podcast_ecog_50hz/podcast_16k.npy \
        --out_dir /path/to/features_50hz \
        --models wav2vec2,hubert,wavlm,hubert_phoneme
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from typing import Dict, List

import h5py
import numpy as np
import torch
from scipy.io import wavfile
from transformers import AutoFeatureExtractor, AutoModel, Wav2Vec2FeatureExtractor

MODEL_REGISTRY: Dict[str, str] = {
    "wav2vec2": "facebook/wav2vec2-base",
    "hubert": "facebook/hubert-base-ls960",
    "wavlm": "microsoft/wavlm-base-plus",
    "hubert_phoneme": "Peacockery/hubert-base-phoneme-en",
}


def load_audio_float32_16k(audio_path: str) -> np.ndarray:
    if audio_path.endswith(".npy"):
        wav = np.load(audio_path).astype(np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return wav
    sr, data = wavfile.read(audio_path)
    if int(sr) != 16000:
        raise ValueError(f"Expected 16000 Hz audio, got {sr} Hz: {audio_path}")
    if np.issubdtype(data.dtype, np.integer):
        wav = (data.astype(np.float32) / float(np.iinfo(data.dtype).max))
    else:
        wav = data.astype(np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav


def load_feature_extractor(model_id: str):
    try:
        return AutoFeatureExtractor.from_pretrained(model_id)
    except Exception as exc:
        print(f"  [WARN] AutoFeatureExtractor failed for {model_id} ({exc}); using default Wav2Vec2FeatureExtractor")
        return Wav2Vec2FeatureExtractor(
            feature_size=1,
            sampling_rate=16000,
            padding_value=0.0,
            do_normalize=True,
            return_attention_mask=True,
        )


@torch.inference_mode()
def extract_single_ssl_model(
    model_key: str,
    model_id: str,
    wav_16k: np.ndarray,
    out_dir: str,
    target_frames_50hz: int = 90000,
    window_sec: float = 20.0,
    left_context_sec: float = 5.0,
    right_context_sec: float = 5.0,
    batch_size: int = 4,
    save_fp16: bool = True,
    device: str = "cuda",
) -> Dict:
    t0 = time.time()
    print(f"\n=== Extracting [{model_key}] ({model_id}) ===")
    fe = load_feature_extractor(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.to(device)
    model.eval()

    stride_samp = 320  # 20 ms @ 16 kHz
    rf_extra = 80      # 400 - 320: exact samples needed so N_frames * 320 + 80 -> N_frames CNN frames
    core_frames = int(round(window_sec * 50))
    left_frames = int(round(left_context_sec * 50))
    right_frames = int(round(right_context_sec * 50))

    # 音声長を target_frames_50hz * 320 に合わせる
    expected_samples = target_frames_50hz * stride_samp
    if len(wav_16k) < expected_samples:
        wav_aligned = np.pad(wav_16k, (0, expected_samples - len(wav_16k)))
    else:
        wav_aligned = wav_16k[:expected_samples]

    # 左右のコンテキスト + 受容野分をゼロパディング
    pad_left = left_frames * stride_samp
    pad_right = right_frames * stride_samp + rf_extra
    wav_padded = np.pad(wav_aligned, (pad_left, pad_right), mode="constant")

    windows = []
    for s_f in range(0, target_frames_50hz, core_frames):
        e_f = min(s_f + core_frames, target_frames_50hz)
        windows.append((s_f, e_f))

    num_layers_total = None
    hidden_dim = None
    out_arrays: List[np.ndarray] = []
    out_dtype = np.float16 if save_fp16 else np.float32
    use_amp = (device.startswith("cuda") and torch.cuda.is_available())

    for b_start in range(0, len(windows), batch_size):
        batch_wins = windows[b_start : b_start + batch_size]
        chunks = []
        core_lens = []
        for s_f, e_f in batch_wins:
            n_core = e_f - s_f
            n_tot_frames = left_frames + n_core + right_frames
            samp_start = s_f * stride_samp  # wav_padded 上で (s_f - left_frames) に対応
            samp_end = samp_start + n_tot_frames * stride_samp + rf_extra
            chunks.append(wav_padded[samp_start:samp_end])
            core_lens.append(n_core)

        inputs = fe(
            chunks,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )
        input_values = inputs["input_values"].to(device, non_blocking=True)
        attention_mask = inputs.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            outputs = model(
                input_values=input_values,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )

        hidden_states = outputs.hidden_states  # tuple of (L+1) tensors: (B, T_out, D)
        if num_layers_total is None:
            num_layers_total = len(hidden_states)
            hidden_dim = int(hidden_states[0].shape[-1])
            out_arrays = [
                np.empty((target_frames_50hz, hidden_dim), dtype=out_dtype)
                for _ in range(num_layers_total)
            ]
            print(f"  Detected {num_layers_total} hidden states (layer_00..layer_{num_layers_total - 1:02d}), dim={hidden_dim}")

        for l_idx, hs in enumerate(hidden_states):
            hs_cpu = hs.detach().to(torch.float16 if save_fp16 else torch.float32).cpu().numpy()
            for i, (s_f, e_f) in enumerate(batch_wins):
                n_core = core_lens[i]
                sl = hs_cpu[i, left_frames : left_frames + n_core]
                if sl.shape[0] != n_core:
                    if sl.shape[0] < n_core:
                        sl = np.pad(sl, ((0, n_core - sl.shape[0]), (0, 0)), mode="edge")
                    else:
                        sl = sl[:n_core]
                out_arrays[l_idx][s_f:e_f] = sl

        del outputs, hidden_states, input_values, attention_mask
        done_w = min(b_start + batch_size, len(windows))
        if (b_start // batch_size + 1) % 5 == 0 or done_w == len(windows):
            print(f"  [{model_key}] windows {done_w:03d}/{len(windows):03d} ({time.time() - t0:.1f}s)")

    h5_path = os.path.join(out_dir, f"{model_key}_50hz.h5")
    with h5py.File(h5_path, "w") as f:
        f.attrs["model_key"] = model_key
        f.attrs["model_id"] = model_id
        f.attrs["sfreq_hz"] = 50.0
        f.attrs["num_layers_total"] = int(num_layers_total or 0)
        f.attrs["hidden_dim"] = int(hidden_dim or 0)
        f.attrs["window_sec"] = window_sec
        f.attrs["left_context_sec"] = left_context_sec
        f.attrs["right_context_sec"] = right_context_sec
        for l_idx, arr in enumerate(out_arrays):
            f.create_dataset(f"layer_{l_idx:02d}", data=arr, compression=None)

    elapsed = time.time() - t0
    print(f"  Saved: {h5_path} ({elapsed:.1f}s)")

    del model, out_arrays
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_key": model_key,
        "model_id": model_id,
        "h5_path": os.path.abspath(h5_path),
        "num_layers_total": int(num_layers_total or 0),
        "hidden_dim": int(hidden_dim or 0),
        "extract_sec": float(elapsed),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract 50 Hz hidden states from HuggingFace SSL models.")
    parser.add_argument("--audio_path", type=str, required=True, help="Path to podcast_16k.npy or podcast_16k.wav")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for .h5 files")
    parser.add_argument(
        "--models",
        type=str,
        default="wav2vec2,hubert,wavlm,hubert_phoneme",
        help="Comma-separated model keys from: wav2vec2,hubert,wavlm,hubert_phoneme",
    )
    parser.add_argument("--target_frames_50hz", type=int, default=90000)
    parser.add_argument("--window_sec", type=float, default=20.0)
    parser.add_argument("--left_context_sec", type=float, default=5.0)
    parser.add_argument("--right_context_sec", type=float, default=5.0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--fp32", action="store_true", help="Save float32 instead of float16")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    wav_16k = load_audio_float32_16k(args.audio_path)
    print(f"Loaded audio: {args.audio_path} | samples={len(wav_16k)} ({len(wav_16k) / 16000.0:.2f}s)")

    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    summaries = []
    for key in model_keys:
        if key not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model key '{key}'. Available: {list(MODEL_REGISTRY)}")
        info = extract_single_ssl_model(
            model_key=key,
            model_id=MODEL_REGISTRY[key],
            wav_16k=wav_16k,
            out_dir=args.out_dir,
            target_frames_50hz=args.target_frames_50hz,
            window_sec=args.window_sec,
            left_context_sec=args.left_context_sec,
            right_context_sec=args.right_context_sec,
            batch_size=args.batch_size,
            save_fp16=not args.fp32,
            device=args.device,
        )
        summaries.append(info)

    meta_path = os.path.join(args.out_dir, "ssl_extract_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "audio_path": os.path.abspath(args.audio_path),
                "models": summaries,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\n[All Done] SSL extraction summary saved to: {os.path.abspath(meta_path)}")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare The "Podcast" ECoG Dataset (OpenNeuro ds005574) for Phase 1-3 Encoding Analysis.

Functions:
  1. Verifies git-annex symlinks (podcast.wav and derivatives/ecogprep/*.fif).
  2. Converts stimuli/podcast.wav to 16 kHz mono float32 WAV (aligned with TIMIT & SSL models).
  3. Loads preprocessed High-Gamma ECoG (.fif) for each subject (sub-01 .. sub-09),
     excludes bad channels, resamples with anti-aliasing to 50 Hz (20 ms step),
     aligns frame count to the audio duration, and saves .npy + electrode metadata JSON.

Usage:
    python3 prepare_podcast_ecog.py \
        --bids_dir /path/to/ds005574 \
        --out_dir /path/to/processed/podcast_ecog_50hz
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import mne
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def check_file_exists_resolved(path: str, label: str) -> str:
    """git-annex シンボリックリンクを含め、実体ファイルが存在するか検証する"""
    if not os.path.lexists(path):
        raise FileNotFoundError(f"[{label}] Path does not exist: {path}")
    real_path = os.path.realpath(path)
    if not os.path.isfile(real_path):
        raise FileNotFoundError(
            f"[{label}] Broken symlink (git-annex content not fetched?): {path} -> {real_path}\n"
            f"Run 'datalad get {path}' or 'git annex get {path}' first."
        )
    return real_path


def prepare_audio_16k(
    wav_path: str,
    out_wav_path: str,
    target_sr: int = 16000,
) -> Dict[str, Any]:
    """音声を読み込み、モノラル・16 kHz・float32 (-1..1) に変換して保存する"""
    real_wav = check_file_exists_resolved(wav_path, "podcast.wav")
    orig_sr, data = wavfile.read(real_wav)

    # float64 (-1..1) へ正規化
    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        wav = data.astype(np.float64) / max_val
    else:
        wav = data.astype(np.float64)

    # ステレオ等の場合はモノラル化
    orig_channels = 1 if wav.ndim == 1 else int(wav.shape[1])
    if wav.ndim > 1:
        wav = wav.mean(axis=1)

    orig_samples = len(wav)
    orig_duration_sec = orig_samples / float(orig_sr)

    if int(orig_sr) != int(target_sr):
        g = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        wav_16k = resample_poly(wav, up, down).astype(np.float32)
    else:
        wav_16k = wav.astype(np.float32)

    # 16-bit PCM WAV (TIMIT の preprocess_timit.py と互換) および float32 npy を保存
    os.makedirs(os.path.dirname(out_wav_path), exist_ok=True)
    wav_pcm16 = np.clip(wav_16k * 32767.0, -32768.0, 32767.0).astype(np.int16)
    wavfile.write(out_wav_path, target_sr, wav_pcm16)

    out_npy_path = os.path.splitext(out_wav_path)[0] + ".npy"
    np.save(out_npy_path, wav_16k)

    duration_sec = len(wav_16k) / float(target_sr)
    return {
        "source_wav": os.path.abspath(wav_path),
        "orig_sr": int(orig_sr),
        "orig_channels": orig_channels,
        "orig_samples": int(orig_samples),
        "orig_duration_sec": orig_duration_sec,
        "target_sr": int(target_sr),
        "num_samples": int(len(wav_16k)),
        "duration_sec": duration_sec,
        "out_wav": os.path.abspath(out_wav_path),
        "out_npy": os.path.abspath(out_npy_path),
    }


def load_tsv_rows(tsv_path: str) -> List[Dict[str, str]]:
    if not os.path.isfile(tsv_path):
        return []
    with open(tsv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return list(reader)


def load_electrode_metadata(
    bids_dir: str,
    sub: str,
) -> Tuple[Dict[str, Dict[str, Any]], set]:
    """
    MNI 座標 (electrodes.tsv) とチャンネル状態 (channels.tsv) を読み込む。
    """
    ieeg_dir = os.path.join(bids_dir, sub, "ieeg")
    elec_tsv = os.path.join(ieeg_dir, f"{sub}_space-MNI152NLin2009aSym_electrodes.tsv")
    chan_tsv = os.path.join(ieeg_dir, f"{sub}_task-podcast_channels.tsv")

    elec_map: Dict[str, Dict[str, Any]] = {}
    for row in load_tsv_rows(elec_tsv):
        name = row.get("name", "").strip()
        if not name:
            continue
        entry: Dict[str, Any] = {"name": name}
        for axis in ("x", "y", "z"):
            val = row.get(axis, "n/a")
            try:
                entry[axis] = float(val)
            except (TypeError, ValueError):
                entry[axis] = None
        for extra_key in ("size", "material", "manufacturer", "group", "hemisphere", "type"):
            if extra_key in row:
                entry[extra_key] = row[extra_key]
        elec_map[name] = entry

    bad_from_tsv = set()
    for row in load_tsv_rows(chan_tsv):
        name = row.get("name", "").strip()
        status = row.get("status", "").strip().lower()
        if name and status == "bad":
            bad_from_tsv.add(name)

    return elec_map, bad_from_tsv


def process_subject(
    bids_dir: str,
    sub: str,
    out_dir: str,
    audio_duration_sec: float,
    target_sfreq: float = 50.0,
    keep_bad_channels: bool = False,
) -> Dict[str, Any]:
    """1被験者の High-Gamma ECoG (.fif) を 50 Hz 化して保存する"""
    fif_path = os.path.join(
        bids_dir, "derivatives", "ecogprep", sub, "ieeg",
        f"{sub}_task-podcast_desc-highgamma_ieeg.fif",
    )
    real_fif = check_file_exists_resolved(fif_path, f"{sub} highgamma fif")

    raw = mne.io.read_raw_fif(real_fif, preload=True, verbose="ERROR")
    orig_sfreq = float(raw.info["sfreq"])
    orig_n_times = int(raw.n_times)
    orig_duration_sec = orig_n_times / orig_sfreq
    all_ch_names = list(raw.ch_names)

    elec_map, bad_from_tsv = load_electrode_metadata(bids_dir, sub)
    bad_from_fif = set(raw.info.get("bads", []))
    bad_all = bad_from_fif | bad_from_tsv

    if not keep_bad_channels:
        good_ch_names = [ch for ch in all_ch_names if ch not in bad_all]
        raw.pick(good_ch_names)
    else:
        good_ch_names = list(all_ch_names)

    # アンチエイリアス付きリサンプリング (50 Hz = 20 ms 間隔)
    if abs(orig_sfreq - target_sfreq) > 1e-6:
        raw.resample(target_sfreq, npad="auto", verbose="ERROR")

    # (n_channels, n_times) -> (n_times, n_channels) float32
    data_tc = raw.get_data().T.astype(np.float32)
    ecog_frames_50hz = int(data_tc.shape[0])
    audio_frames_50hz = int(math.floor(audio_duration_sec * target_sfreq))
    aligned_frames = min(ecog_frames_50hz, audio_frames_50hz)

    data_aligned = data_tc[:aligned_frames]

    # NaN / Inf チェック
    n_nonfinite = int(np.size(data_aligned) - np.isfinite(data_aligned).sum())
    if n_nonfinite > 0:
        print(f"  [WARN] {sub}: Found {n_nonfinite} non-finite values; replacing with 0.0")
        data_aligned = np.nan_to_num(data_aligned, nan=0.0, posinf=0.0, neginf=0.0)

    sub_out_npy = os.path.join(out_dir, f"{sub}_highgamma_{int(round(target_sfreq))}hz.npy")
    np.save(sub_out_npy, data_aligned)

    electrodes_info = []
    matched_mni = 0
    for ch in good_ch_names:
        info = elec_map.get(ch, {"name": ch, "x": None, "y": None, "z": None})
        if info.get("x") is not None:
            matched_mni += 1
        electrodes_info.append(info)

    sub_meta = {
        "subject": sub,
        "source_fif": os.path.abspath(fif_path),
        "orig_sfreq": orig_sfreq,
        "orig_n_times": orig_n_times,
        "orig_duration_sec": orig_duration_sec,
        "target_sfreq": target_sfreq,
        "ecog_frames_before_trim": ecog_frames_50hz,
        "audio_frames_target": audio_frames_50hz,
        "aligned_frames": aligned_frames,
        "duration_diff_sec": orig_duration_sec - audio_duration_sec,
        "n_channels_total": len(all_ch_names),
        "n_bad_fif": len(bad_from_fif),
        "n_bad_tsv": len(bad_from_tsv),
        "n_bad_union": len(bad_all),
        "n_channels_kept": len(good_ch_names),
        "n_channels_with_mni": matched_mni,
        "channel_names": good_ch_names,
        "bad_channels": sorted(bad_all),
        "electrodes": electrodes_info,
        "out_npy": os.path.abspath(sub_out_npy),
        "shape": list(data_aligned.shape),
    }

    sub_meta_path = os.path.join(out_dir, f"{sub}_meta.json")
    with open(sub_meta_path, "w", encoding="utf-8") as f:
        json.dump(sub_meta, f, indent=2, ensure_ascii=False)

    print(
        f"  [{sub}] orig={orig_sfreq:.1f}Hz ({orig_duration_sec:.2f}s, diff={orig_duration_sec - audio_duration_sec:+.2f}s) "
        f"| ch: {len(good_ch_names)}/{len(all_ch_names)} (MNI:{matched_mni}, bad:{len(bad_all)}) "
        f"| saved: {tuple(data_aligned.shape)}"
    )
    return sub_meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Podcast ECoG (ds005574) High-Gamma at 50 Hz and 16 kHz audio.")
    parser.add_argument("--bids_dir", type=str, required=True, help="Root directory of ds005574 dataset")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for 50 Hz ECoG and 16 kHz audio")
    parser.add_argument("--subjects", type=str, default="all", help="Comma-separated subjects (e.g. 'sub-01,sub-02') or 'all'")
    parser.add_argument("--target_sfreq", type=float, default=50.0, help="Target ECoG sampling rate in Hz (default: 50.0)")
    parser.add_argument("--audio_sr", type=int, default=16000, help="Target audio sampling rate in Hz (default: 16000)")
    parser.add_argument("--keep_bad_channels", action="store_true", help="Do not drop bad channels")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("=== [1/2] Preparing 16 kHz Mono Audio ===")
    audio_path = os.path.join(args.bids_dir, "stimuli", "podcast.wav")
    out_wav_path = os.path.join(args.out_dir, "podcast_16k.wav")
    audio_meta = prepare_audio_16k(audio_path, out_wav_path, target_sr=args.audio_sr)
    print(
        f"  Audio: {audio_meta['orig_sr']}Hz ({audio_meta['orig_channels']}ch, {audio_meta['orig_duration_sec']:.2f}s) "
        f"-> {audio_meta['target_sr']}Hz mono ({audio_meta['num_samples']} samples, {audio_meta['duration_sec']:.2f}s)"
    )

    if args.subjects.strip().lower() == "all":
        ecogprep_dir = os.path.join(args.bids_dir, "derivatives", "ecogprep")
        subjects = sorted(
            d for d in os.listdir(ecogprep_dir)
            if d.startswith("sub-") and os.path.isdir(os.path.join(ecogprep_dir, d))
        )
    else:
        subjects = [s.strip() for s in args.subjects.split(",") if s.strip()]

    print(f"\n=== [2/2] Preparing High-Gamma ECoG ({args.target_sfreq:.1f} Hz) for {len(subjects)} subjects ===")
    subject_summaries = []
    total_channels = 0
    for sub in subjects:
        meta = process_subject(
            bids_dir=args.bids_dir,
            sub=sub,
            out_dir=args.out_dir,
            audio_duration_sec=audio_meta["duration_sec"],
            target_sfreq=args.target_sfreq,
            keep_bad_channels=args.keep_bad_channels,
        )
        subject_summaries.append({
            "subject": meta["subject"],
            "orig_sfreq": meta["orig_sfreq"],
            "orig_duration_sec": meta["orig_duration_sec"],
            "duration_diff_sec": meta["duration_diff_sec"],
            "n_channels_kept": meta["n_channels_kept"],
            "n_channels_with_mni": meta["n_channels_with_mni"],
            "aligned_frames": meta["aligned_frames"],
            "out_npy": meta["out_npy"],
        })
        total_channels += meta["n_channels_kept"]

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "bids_dir": os.path.abspath(args.bids_dir),
        "target_sfreq": args.target_sfreq,
        "audio": audio_meta,
        "num_subjects": len(subjects),
        "total_channels_kept": total_channels,
        "subjects": subject_summaries,
    }
    summary_path = os.path.join(args.out_dir, "dataset_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[Done] Total kept channels across {len(subjects)} subjects: {total_channels}")
    print(f"       Summary saved to: {os.path.abspath(summary_path)}")


if __name__ == "__main__":
    main()
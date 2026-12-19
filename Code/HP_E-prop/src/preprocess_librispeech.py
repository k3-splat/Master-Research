#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Preprocess LibriSpeech (.flac) into the exact TIMIT-compatible pickle format
for HCP E-prop CPC pretraining (`src_cpc/train.py --timit_dir <out_dir>`).

Output directory layout (compatible with timit_v1):
  <out_dir>/
    ├── train/
    │   ├── filter_banks.pickle          (list of float32 ndarray (T, 123))
    │   ├── metadata.pickle              (list of dict)
    │   ├── phonems.pickle               (dummy int64 zeros (T,))
    │   ├── reduced_phonems.pickle       (dummy int64 zeros (T,))
    │   ├── ctc_phonems.pickle           (dummy int64 zeros (1,))
    │   └── ctc_reduced_phonems.pickle   (dummy int64 zeros (1,))
    ├── develop/                         (same structure as train/)
    ├── test -> develop                  (symlink by default, or real split if --test_subsets given)
    ├── train_norm_stats.npz             (fbank_mean, fbank_std, mfcc_mean, mfcc_std)
    └── preprocess_meta.json             (summary stats & config)

Features:
  - Exact TIMIT fbank spec: 40 log-mel + 1 log-energy + delta + delta-delta (123 dim @ 100 Hz,
    winlen=25ms, winstep=10ms, Hamming, preemph=0.97).
  - Energy-based leading/trailing silence trimming (VAD) with safety padding.
  - Balanced chunking into 6-8 s segments (avoids short tail fragments while preserving context).
  - Utterance/chunk-level CMVN (default) or global CMVN.
  - Speaker-level nested subsetting (--max_train_hours 10 / 30 / 100) for scaling experiments.

Usage:
    python3 preprocess_librispeech.py \
        --libri_root /home/s6326521/Master-Research/Code/HP_E-prop/data/raw/librispeech/LibriSpeech \
        --out_dir /home/s6326521/Master-Research/Code/HP_E-prop/data/processed/librispeech_10h \
        --max_train_hours 10.0
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import pickle
import random
import time
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf
from python_speech_features import delta, fbank


def trim_silence_rms(
    wav: np.ndarray,
    sr: int = 16000,
    top_db: float = 30.0,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    pad_sec: float = 0.15,
) -> np.ndarray:
    """
    発話内の最大 RMS（99 パーセンタイル基準）から -top_db 以上の区間を音声とみなし、
    前後の無音区間を pad_sec の余白を残してトリミングする。
    """
    n_samples = len(wav)
    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sr * hop_ms / 1000.0)))
    if n_samples <= frame_len:
        return wav

    n_frames = 1 + (n_samples - frame_len) // hop_len
    if n_frames <= 1:
        return wav

    strides = (wav.strides[0] * hop_len, wav.strides[0])
    frames = np.lib.stride_tricks.as_strided(wav, shape=(n_frames, frame_len), strides=strides)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)

    ref_rms = float(np.percentile(rms, 99))
    if ref_rms < 1e-6:
        return wav

    thresh = ref_rms * (10.0 ** (-top_db / 20.0))
    active = np.nonzero(rms >= thresh)[0]
    if len(active) == 0:
        return wav

    pad_samples = int(round(pad_sec * sr))
    start_sample = max(0, int(active[0]) * hop_len - pad_samples)
    end_sample = min(n_samples, int(active[-1]) * hop_len + frame_len + pad_samples)
    return wav[start_sample:end_sample]


def split_balanced_chunks(
    wav: np.ndarray,
    sr: int = 16000,
    chunk_min_sec: float = 6.0,
    chunk_max_sec: float = 8.0,
    min_utt_sec: float = 1.5,
) -> List[np.ndarray]:
    """
    音声を概ね [chunk_min_sec, chunk_max_sec] に収まるように均等分割する。
    - chunk_max_sec 以下の発話は分割せずそのまま返す（min_utt_sec 未満は除外）。
    - chunk_max_sec 超の発話は ceil(dur / chunk_max_sec) 個へ等分し、短い端数を防ぐ。
    """
    dur = len(wav) / float(sr)
    if dur < min_utt_sec:
        return []
    if dur <= chunk_max_sec:
        return [wav]

    n_chunks = int(math.ceil(dur / chunk_max_sec))
    chunk_samples = len(wav) // n_chunks
    chunks: List[np.ndarray] = []
    for k in range(n_chunks):
        s = k * chunk_samples
        e = (k + 1) * chunk_samples if k < n_chunks - 1 else len(wav)
        seg = wav[s:e]
        if len(seg) / float(sr) >= min_utt_sec:
            chunks.append(seg)
    return chunks


def extract_timit_identical_fbank_123(
    wav: np.ndarray,
    sr: int = 16000,
) -> np.ndarray:
    """
    TIMIT 前処理と完全同一の 123 次元 fbank (100 Hz) を抽出する。
    40 log-mel + 1 log-energy + delta + delta-delta.
    """
    fbs, energy = fbank(
        wav.astype(np.float64),
        samplerate=sr,
        winlen=0.025,
        winstep=0.010,
        nfilt=40,
        nfft=512,
        lowfreq=0,
        highfreq=None,
        preemph=0.97,
        winfunc=np.hamming,
    )
    log_fb = np.log(np.maximum(fbs, 1e-10))
    log_e = np.log(np.maximum(energy, 1e-10))[:, np.newaxis]
    static = np.concatenate([log_fb, log_e], axis=1)  # (T, 41)
    d1 = delta(static, 2)
    d2 = delta(d1, 2)
    feat = np.concatenate([static, d1, d2], axis=1).astype(np.float32)  # (T, 123)
    return feat


def apply_utterance_cmvn(feat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """発話（チャンク）単位で各次元を平均 0・標準偏差 1 に正規化する。"""
    mean = feat.mean(axis=0, keepdims=True)
    std = np.maximum(feat.std(axis=0, keepdims=True), eps)
    return ((feat - mean) / std).astype(np.float32)


def collect_speaker_files(subset_dirs: List[str]) -> Dict[str, List[Tuple[str, str, str]]]:
    """
    LibriSpeech のサブセットディレクトリ群から .flac ファイルを収集し、
    speaker_id ごとに [(utt_id, speaker_id, flac_path), ...] を返す。
    """
    spk_map: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    for sub_dir in subset_dirs:
        if not os.path.isdir(sub_dir):
            raise FileNotFoundError(f"LibriSpeech subset directory not found: {sub_dir}")
        flac_files = sorted(glob.glob(os.path.join(sub_dir, "*", "*", "*.flac")))
        for fpath in flac_files:
            utt_id = os.path.splitext(os.path.basename(fpath))[0]
            parts = utt_id.split("-")
            spk_id = parts[0] if len(parts) >= 1 else os.path.basename(os.path.dirname(os.path.dirname(fpath)))
            spk_map[spk_id].append((utt_id, spk_id, fpath))
    return spk_map


def select_speakers_by_hours(
    spk_map: Dict[str, List[Tuple[str, str, str]]],
    max_hours: float,
    seed: int = 42,
) -> List[Tuple[str, str, str]]:
    """
    話者単位でシャッフルし、累積音声長が max_hours に達するまで発話リストを収集する。
    seed を固定することで 10h ⊂ 30h ⊂ 100h の厳密な包含関係を保証する。
    max_hours <= 0 の場合は全話者を返す。
    """
    spk_ids = sorted(spk_map.keys())
    rng = random.Random(seed)
    rng.shuffle(spk_ids)

    if max_hours <= 0.0:
        all_items: List[Tuple[str, str, str]] = []
        for spk in spk_ids:
            all_items.extend(spk_map[spk])
        return all_items

    target_sec = max_hours * 3600.0
    selected: List[Tuple[str, str, str]] = []
    acc_sec = 0.0

    for spk in spk_ids:
        spk_items = spk_map[spk]
        spk_sec = 0.0
        for _uid, _sid, fpath in spk_items:
            info = sf.info(fpath)
            spk_sec += float(info.frames) / float(info.samplerate)
        selected.extend(spk_items)
        acc_sec += spk_sec
        if acc_sec >= target_sec:
            break

    return selected


def save_pickle(path: str, obj: Any) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def process_and_save_split(
    split_dir_name: str,
    items: List[Tuple[str, str, str]],
    out_dir: str,
    cmvn_mode: str,
    trim_top_db: float,
    trim_pad_sec: float,
    chunk_min_sec: float,
    chunk_max_sec: float,
    min_utt_sec: float,
    global_mean: np.ndarray | None = None,
    global_std: np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    1 つの split ('train' / 'develop' / 'test') を前処理し、TIMIT 完全互換の pickle 群として保存する。
    """
    t0 = time.time()
    split_out = os.path.join(out_dir, split_dir_name)
    os.makedirs(split_out, exist_ok=True)

    filter_banks: List[np.ndarray] = []
    metadata: List[Dict[str, Any]] = []
    phonems: List[np.ndarray] = []
    reduced_phonems: List[np.ndarray] = []
    ctc_phonems: List[np.ndarray] = []
    ctc_reduced_phonems: List[np.ndarray] = []

    total_raw_sec = 0.0
    total_trimmed_sec = 0.0
    total_frames = 0
    chunk_durs: List[float] = []

    sum_feat = np.zeros(123, dtype=np.float64)
    sum_sq_feat = np.zeros(123, dtype=np.float64)

    for idx, (utt_id, spk_id, fpath) in enumerate(items, start=1):
        wav, sr = sf.read(fpath, dtype="float32")
        if sr != 16000:
            raise ValueError(f"Expected 16000 Hz audio, got {sr} Hz: {fpath}")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)

        total_raw_sec += len(wav) / float(sr)

        if trim_top_db > 0.0:
            wav = trim_silence_rms(wav, sr=sr, top_db=trim_top_db, pad_sec=trim_pad_sec)
        total_trimmed_sec += len(wav) / float(sr)

        chunks = split_balanced_chunks(
            wav,
            sr=sr,
            chunk_min_sec=chunk_min_sec,
            chunk_max_sec=chunk_max_sec,
            min_utt_sec=min_utt_sec,
        )
        for c_i, seg in enumerate(chunks):
            seg_dur = len(seg) / float(sr)
            feat = extract_timit_identical_fbank_123(seg, sr=sr)
            n_frames = int(feat.shape[0])
            if n_frames < 10:
                continue

            chunk_id = f"{utt_id}_c{c_i:02d}" if len(chunks) > 1 else utt_id
            if cmvn_mode == "utt":
                feat = apply_utterance_cmvn(feat)
            elif cmvn_mode == "global" and global_mean is not None and global_std is not None:
                feat = ((feat - global_mean) / global_std).astype(np.float32)

            sum_feat += feat.astype(np.float64).sum(axis=0)
            sum_sq_feat += (feat.astype(np.float64) ** 2).sum(axis=0)

            filter_banks.append(feat)
            metadata.append({
                "utt_id": chunk_id,
                "speaker_id": spk_id,
                "source_flac": fpath,
                "n_frames": n_frames,
                "duration_sec": float(seg_dur),
            })
            # CPC 学習時は未使用だが、TIMIT ローダの互換性のためにダミー配列を揃える
            dummy_frame_phn = np.zeros((n_frames,), dtype=np.int64)
            dummy_ctc_phn = np.zeros((1,), dtype=np.int64)
            phonems.append(dummy_frame_phn)
            reduced_phonems.append(dummy_frame_phn)
            ctc_phonems.append(dummy_ctc_phn)
            ctc_reduced_phonems.append(dummy_ctc_phn)

            total_frames += n_frames
            chunk_durs.append(seg_dur)

        if idx % 1000 == 0 or idx == len(items):
            print(
                f"  [{split_dir_name}] {idx:5d}/{len(items):5d} utts | "
                f"chunks={len(filter_banks):5d} | kept={sum(chunk_durs)/3600.0:.2f}h ({time.time() - t0:.1f}s)"
            )

    computed_mean = (sum_feat / max(total_frames, 1)).astype(np.float32)
    computed_var = np.maximum(sum_sq_feat / max(total_frames, 1) - computed_mean.astype(np.float64) ** 2, 1e-12)
    computed_std = np.sqrt(computed_var).astype(np.float32)

    # global CMVN (train 時) はここで正規化を適用してから保存
    if cmvn_mode == "global" and global_mean is None:
        filter_banks = [((fb - computed_mean) / computed_std).astype(np.float32) for fb in filter_banks]

    print(f"  [{split_dir_name}] Saving pickle files to {split_out} ...")
    save_pickle(os.path.join(split_out, "filter_banks.pickle"), filter_banks)
    save_pickle(os.path.join(split_out, "metadata.pickle"), metadata)
    save_pickle(os.path.join(split_out, "phonems.pickle"), phonems)
    save_pickle(os.path.join(split_out, "reduced_phonems.pickle"), reduced_phonems)
    save_pickle(os.path.join(split_out, "ctc_phonems.pickle"), ctc_phonems)
    save_pickle(os.path.join(split_out, "ctc_reduced_phonems.pickle"), ctc_reduced_phonems)

    stats = {
        "split": split_dir_name,
        "n_source_utts": len(items),
        "n_chunks": len(filter_banks),
        "n_speakers": len({m["speaker_id"] for m in metadata}),
        "total_raw_hours": total_raw_sec / 3600.0,
        "total_trimmed_hours": total_trimmed_sec / 3600.0,
        "total_kept_hours": sum(chunk_durs) / 3600.0,
        "total_frames_100hz": total_frames,
        "chunk_dur_mean_sec": float(np.mean(chunk_durs)) if chunk_durs else 0.0,
        "chunk_dur_min_sec": float(np.min(chunk_durs)) if chunk_durs else 0.0,
        "chunk_dur_max_sec": float(np.max(chunk_durs)) if chunk_durs else 0.0,
        "elapsed_sec": time.time() - t0,
        "fbank_mean": computed_mean,
        "fbank_std": computed_std,
    }
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess LibriSpeech into TIMIT-compatible pickle format for HCP E-prop."
    )
    parser.add_argument(
        "--libri_root",
        type=str,
        required=True,
        help="Path to LibriSpeech root directory (containing train-clean-100, dev-clean, etc.)",
    )
    parser.add_argument(
        "--train_subsets",
        type=str,
        nargs="+",
        default=["train-clean-100"],
        help="Training subset folder names under --libri_root (default: train-clean-100)",
    )
    parser.add_argument(
        "--dev_subsets",
        type=str,
        nargs="+",
        default=["dev-clean"],
        help="Dev subset folder names under --libri_root (default: dev-clean)",
    )
    parser.add_argument(
        "--test_subsets",
        type=str,
        nargs="*",
        default=[],
        help="Optional test subset folder names (if empty, creates symlink test -> develop for TIMIT loader compatibility)",
    )
    parser.add_argument("--out_dir", type=str, required=True, help="Output processed directory")
    parser.add_argument(
        "--max_train_hours",
        type=float,
        default=10.0,
        help="Max training hours by speaker-level subsetting (e.g., 10, 30, 100; <=0 for all)",
    )
    parser.add_argument(
        "--max_dev_hours",
        type=float,
        default=2.0,
        help="Max dev hours (default: 2.0h for fast validation; <=0 for all dev-clean ~5.4h)",
    )
    parser.add_argument(
        "--max_test_hours",
        type=float,
        default=2.0,
        help="Max test hours if --test_subsets is specified (default: 2.0h)",
    )
    parser.add_argument(
        "--cmvn_mode",
        type=str,
        default="utt",
        choices=["utt", "global", "none"],
        help="Feature normalization mode: 'utt' (utterance/chunk CMVN, default), 'global', or 'none'",
    )
    parser.add_argument(
        "--trim_top_db",
        type=float,
        default=30.0,
        help="Leading/trailing silence trimming threshold in dB below peak RMS (<=0 to disable, default: 30.0)",
    )
    parser.add_argument(
        "--trim_pad_sec",
        type=float,
        default=0.15,
        help="Safety margin kept before/after trimmed speech in sec (default: 0.15)",
    )
    parser.add_argument(
        "--chunk_min_sec",
        type=float,
        default=6.0,
        help="Target minimum chunk length in sec (default: 6.0)",
    )
    parser.add_argument(
        "--chunk_max_sec",
        type=float,
        default=8.0,
        help="Maximum chunk length in sec; longer utterances are balanced-split (default: 8.0)",
    )
    parser.add_argument(
        "--min_utt_sec",
        type=float,
        default=1.5,
        help="Drop trimmed chunks shorter than this duration in sec (default: 1.5)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for speaker-level subsetting")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.time()

    print("============================================================")
    print("LibriSpeech Preprocessing (TIMIT-Compatible Pickle Format)")
    print(f"  libri_root      : {args.libri_root}")
    print(f"  train_subsets   : {args.train_subsets} (max_hours={args.max_train_hours})")
    print(f"  dev_subsets     : {args.dev_subsets} (max_hours={args.max_dev_hours})")
    print(f"  test_subsets    : {args.test_subsets if args.test_subsets else 'symlink -> develop'}")
    print(f"  out_dir         : {args.out_dir}")
    print(f"  cmvn_mode       : {args.cmvn_mode}")
    print(f"  VAD trim        : top_db={args.trim_top_db}, pad={args.trim_pad_sec}s")
    print(f"  chunking        : [{args.chunk_min_sec}s, {args.chunk_max_sec}s], min_utt={args.min_utt_sec}s")
    print(f"  seed            : {args.seed}")
    print("============================================================")

    train_dirs = [os.path.join(args.libri_root, s) for s in args.train_subsets]
    dev_dirs = [os.path.join(args.libri_root, s) for s in args.dev_subsets]

    print("\n=== [1/4] Collecting & Subsetting Speakers ===")
    train_spk_map = collect_speaker_files(train_dirs)
    dev_spk_map = collect_speaker_files(dev_dirs)

    train_items = select_speakers_by_hours(train_spk_map, args.max_train_hours, seed=args.seed)
    dev_items = select_speakers_by_hours(dev_spk_map, args.max_dev_hours, seed=args.seed)
    print(f"  Train selected: {len(train_items)} utts from {len({x[1] for x in train_items})} speakers")
    print(f"  Dev   selected: {len(dev_items)} utts from {len({x[1] for x in dev_items})} speakers")

    print("\n=== [2/4] Processing Train Split (train/) ===")
    train_stats = process_and_save_split(
        split_dir_name="train",
        items=train_items,
        out_dir=args.out_dir,
        cmvn_mode=args.cmvn_mode,
        trim_top_db=args.trim_top_db,
        trim_pad_sec=args.trim_pad_sec,
        chunk_min_sec=args.chunk_min_sec,
        chunk_max_sec=args.chunk_max_sec,
        min_utt_sec=args.min_utt_sec,
    )

    # train_norm_stats.npz を TIMIT と同一キー構成で保存
    # ※ cmvn_mode=='utt' または 'global' の場合、すでに filter_banks.pickle 内が正規化済みのため
    #   train.py 側で二重正規化されないよう mean=0, std=1 を保存する。
    if args.cmvn_mode in ("utt", "global"):
        save_fbank_mean = np.zeros(123, dtype=np.float32)
        save_fbank_std = np.ones(123, dtype=np.float32)
    else:
        save_fbank_mean = train_stats["fbank_mean"]
        save_fbank_std = train_stats["fbank_std"]

    norm_stats_path = os.path.join(args.out_dir, "train_norm_stats.npz")
    np.savez(
        norm_stats_path,
        fbank_mean=save_fbank_mean,
        fbank_std=save_fbank_std,
        mfcc_mean=np.zeros(39, dtype=np.float32),
        mfcc_std=np.ones(39, dtype=np.float32),
    )

    print("\n=== [3/4] Processing Dev Split (develop/) ===")
    dev_stats = process_and_save_split(
        split_dir_name="develop",
        items=dev_items,
        out_dir=args.out_dir,
        cmvn_mode=args.cmvn_mode,
        trim_top_db=args.trim_top_db,
        trim_pad_sec=args.trim_pad_sec,
        chunk_min_sec=args.chunk_min_sec,
        chunk_max_sec=args.chunk_max_sec,
        min_utt_sec=args.min_utt_sec,
        global_mean=train_stats["fbank_mean"] if args.cmvn_mode == "global" else None,
        global_std=train_stats["fbank_std"] if args.cmvn_mode == "global" else None,
    )

    print("\n=== [4/4] Preparing Test Split (test/) ===")
    test_dir_path = os.path.join(args.out_dir, "test")
    test_stats: Dict[str, Any] | None = None
    if args.test_subsets:
        test_dirs = [os.path.join(args.libri_root, s) for s in args.test_subsets]
        test_spk_map = collect_speaker_files(test_dirs)
        test_items = select_speakers_by_hours(test_spk_map, args.max_test_hours, seed=args.seed)
        print(f"  Test  selected: {len(test_items)} utts from {len({x[1] for x in test_items})} speakers")
        test_stats = process_and_save_split(
            split_dir_name="test",
            items=test_items,
            out_dir=args.out_dir,
            cmvn_mode=args.cmvn_mode,
            trim_top_db=args.trim_top_db,
            trim_pad_sec=args.trim_pad_sec,
            chunk_min_sec=args.chunk_min_sec,
            chunk_max_sec=args.chunk_max_sec,
            min_utt_sec=args.min_utt_sec,
            global_mean=train_stats["fbank_mean"] if args.cmvn_mode == "global" else None,
            global_std=train_stats["fbank_std"] if args.cmvn_mode == "global" else None,
        )
    else:
        if os.path.islink(test_dir_path):
            os.unlink(test_dir_path)
        if not os.path.exists(test_dir_path):
            os.symlink("develop", test_dir_path)
            print(f"  Created symlink: {test_dir_path} -> develop")
        else:
            print(f"  [SKIP] Existing test directory preserved: {test_dir_path}")

    for st in (train_stats, dev_stats, test_stats):
        if st is not None:
            st.pop("fbank_mean", None)
            st.pop("fbank_std", None)

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": "librispeech",
        "config": vars(args),
        "train": train_stats,
        "develop": dev_stats,
        "test": test_stats if test_stats is not None else "symlink -> develop",
        "total_elapsed_sec": time.time() - t_all,
    }
    meta_path = os.path.join(args.out_dir, "preprocess_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("\n============================================================")
    print(f"[Done in {(time.time() - t_all) / 60.0:.1f} min]")
    print(
        f"  Train   : {train_stats['n_chunks']} chunks ({train_stats['total_kept_hours']:.2f}h, "
        f"mean={train_stats['chunk_dur_mean_sec']:.2f}s)"
    )
    print(
        f"  Develop : {dev_stats['n_chunks']} chunks ({dev_stats['total_kept_hours']:.2f}h, "
        f"mean={dev_stats['chunk_dur_mean_sec']:.2f}s)"
    )
    print(f"  Test    : {'symlink -> develop' if test_stats is None else f\"{test_stats['n_chunks']} chunks\"}")
    print(f"  Norm    : {norm_stats_path}")
    print(f"  Meta    : {meta_path}")
    print("============================================================")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone TIMIT Preprocessing Script for HP E-prop & CTC Evaluation.

Generates:
  - 123-dim log Mel-filterbank features (40 log-mel + 1 log-energy + delta + delta-delta)
  - 39-dim MFCC features (13 MFCC + delta + delta-delta)
  - 61-phoneme & 39-phoneme framewise labels
  - 61-phoneme & 39-phoneme CTC target sequences (collapsed consecutive duplicates)
  - 61 -> 39 phoneme reduction mapping & preprocessing metadata JSON

Usage:
    python3 src/preprocess_timit.py \
        --raw_dir /path/to/raw/TIMIT \
        --out_dir /path/to/data/processed/timit_v1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import tempfile
from datetime import datetime
from itertools import groupby
from typing import Dict, List, Tuple

import numpy as np
from python_speech_features import delta, fbank, mfcc
from scipy.io import wavfile
from sphfile import SPHFile

# =============================================================================
# 1. TIMIT 標準分割 (Halberstadt 1998) および 61 -> 39 音素縮約テーブル (Graves)
# =============================================================================
DEVELOP_SELECTION = {
    'dr2/mgwt0', 'dr2/mpdf0', 'dr2/mjar0', 'dr2/mmdm2', 'dr2/mmdb1',
    'dr4/fgjd0', 'dr4/fjmg0', 'dr4/fadg0', 'dr4/fnmr0', 'dr4/frew0',
    'dr4/mteb0', 'dr4/fedw0', 'dr4/mdls0', 'dr4/fsem0', 'dr4/fdms0',
    'dr4/mroa0', 'dr4/mbns0', 'dr5/fcal1', 'dr5/fmah0', 'dr5/mrws1',
    'dr8/fjsj0', 'dr8/majc0', 'dr6/fdrw0', 'dr6/mjfc0', 'dr6/mrjr0',
    'dr7/mdlf0', 'dr7/mers0', 'dr7/fmml0', 'dr7/mrcs0', 'dr7/mrjm4',
    'dr7/mdvc0', 'dr1/faks0', 'dr1/fdac1', 'dr1/mjsw0', 'dr1/mreb0',
    'dr1/fjem0', 'dr3/mmwh0', 'dr3/mglb0', 'dr3/fkms0', 'dr3/mgjf0',
    'dr3/mtdt0', 'dr3/mrtk0', 'dr3/mtaa0', 'dr3/mcsh0', 'dr3/mmjr0',
    'dr3/mwjg0', 'dr3/mbdg0', 'dr3/fcmh0', 'dr3/mbwm0', 'dr3/mthc0',
}

CORE_TEST_SELECTION = {
    'dr2/fpas0', 'dr2/mtas1', 'dr2/mwew0', 'dr4/mtls0', 'dr4/mlll0',
    'dr4/fjlm0', 'dr5/fnlp0', 'dr5/mbpm0', 'dr5/mklt0', 'dr8/fmld0',
    'dr8/mpam0', 'dr8/mjln0', 'dr6/mcmj0', 'dr6/fmgd0', 'dr6/mjdh0',
    'dr7/fdhc0', 'dr7/mnjm0', 'dr7/mgrt0', 'dr1/mdab0', 'dr1/felc0',
    'dr1/mwbt0', 'dr3/fpkt0', 'dr3/mjmp0', 'dr3/mlnt0',
}

PHONEME_REDUCTION_TABLE: Dict[str, str] = {
    'ao': 'aa',
    'ax': 'ah',
    'ax-h': 'ah',
    'axr': 'er',
    'hv': 'hh',
    'ix': 'ih',
    'el': 'l',
    'em': 'm',
    'en': 'n',
    'nx': 'n',
    'eng': 'ng',
    'zh': 'sh',
    'pcl': 'sil',
    'tcl': 'sil',
    'kcl': 'sil',
    'bcl': 'sil',
    'dcl': 'sil',
    'gcl': 'sil',
    'h#': 'sil',
    'pau': 'sil',
    'epi': 'sil',
    'ux': 'uw',
    'q': 'sil',
}

# =============================================================================
# 2. ユーティリティ関数
# =============================================================================
def resolve_entry_case_insensitive(parent_dir: str, target_name: str) -> str:
    """parent_dir 内で大文字・小文字を区別せずに target_name に一致する実パスを返す"""
    target_lower = target_name.lower()
    for entry in os.listdir(parent_dir):
        if entry.lower() == target_lower:
            return os.path.join(parent_dir, entry)
    raise FileNotFoundError(
        f"Entry '{target_name}' (case-insensitive) not found in '{parent_dir}'"
    )


def get_speaker_file_tuples(
    speaker_path: str,
    exclude_sa: bool = True,
) -> List[Tuple[str, str, str, str]]:
    """大文字・小文字を問わず (wav, phn, wrd, txt) ファイル名の組を収集する"""
    entries = sorted(os.listdir(speaker_path))
    if not entries:
        raise RuntimeError(f"Speaker directory is empty: {speaker_path}")

    lower_to_actual = {name.lower(): name for name in entries}
    tuples: List[Tuple[str, str, str, str]] = []

    for name in entries:
        name_lower = name.lower()
        if not name_lower.endswith('.wav'):
            continue
        if exclude_sa and name_lower.startswith('sa'):
            continue

        stem_lower = name_lower[:-4]
        phn_key = stem_lower + '.phn'
        wrd_key = stem_lower + '.wrd'
        txt_key = stem_lower + '.txt'

        for key in (phn_key, wrd_key, txt_key):
            if key not in lower_to_actual:
                raise FileNotFoundError(f"Missing '{key}' for '{name}' in '{speaker_path}'")

        tuples.append((
            name,
            lower_to_actual[phn_key],
            lower_to_actual[wrd_key],
            lower_to_actual[txt_key],
        ))
    return tuples


def read_timit_wav(wav_path: str, tmp_dir: str) -> Tuple[int, np.ndarray]:
    """NIST SPHERE形式・通常RIFF WAV形式の両方に対応して音声波形を読み込む"""
    with open(wav_path, 'rb') as f:
        header = f.read(8)

    if header.startswith(b'NIST_1A'):
        os.makedirs(tmp_dir, exist_ok=True)
        fd, tmp_wav_path = tempfile.mkstemp(prefix='timit_', suffix='.wav', dir=tmp_dir)
        os.close(fd)
        try:
            sph = SPHFile(wav_path)
            sph.write_wav(tmp_wav_path)
            fs, wav = wavfile.read(tmp_wav_path)
        finally:
            if os.path.exists(tmp_wav_path):
                os.remove(tmp_wav_path)
    else:
        fs, wav = wavfile.read(wav_path)

    return int(fs), wav


def extract_acoustic_features(
    wav_path: str,
    tmp_dir: str,
    n_filter_bank: int = 40,
    n_mfcc: int = 13,
    winlen: float = 0.025,
    winstep: float = 0.010,
    preemph: float = 0.97,
    delta_n: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    1発話の音声から以下を抽出する:
      - log_fbank_123: (T, 123) float32 (40 log-mel + 1 log-energy + delta + delta-delta)
      - mfcc_39:       (T, 39)  float32 (13 MFCC + delta + delta-delta)
    """
    fs, wav = read_timit_wav(wav_path, tmp_dir=tmp_dir)

    # 40次元メルフィルタバンク + 1次元フレームエネルギー (ハミング窓)
    fbs, energy = fbank(
        wav,
        samplerate=fs,
        winlen=winlen,
        winstep=winstep,
        nfilt=n_filter_bank,
        preemph=preemph,
        winfunc=np.hamming,
    )
    eps = np.finfo(np.float64).eps
    log_fbs = np.log(np.maximum(fbs, eps))
    log_energy = np.log(np.maximum(energy, eps))
    log_fbank_41 = np.concatenate([log_fbs, log_energy[:, None]], axis=1)

    fb_d1 = delta(log_fbank_41, delta_n)
    fb_d2 = delta(fb_d1, delta_n)
    log_fbank_123 = np.concatenate([log_fbank_41, fb_d1, fb_d2], axis=1).astype(np.float32)

    # 13次元 MFCC (0次は対数エネルギー、ハミング窓)
    mfcc_13 = mfcc(
        wav,
        samplerate=fs,
        winlen=winlen,
        winstep=winstep,
        numcep=n_mfcc,
        nfilt=26,
        preemph=preemph,
        appendEnergy=True,
        winfunc=np.hamming,
    )
    mc_d1 = delta(mfcc_13, delta_n)
    mc_d2 = delta(mc_d1, delta_n)
    mfcc_39 = np.concatenate([mfcc_13, mc_d1, mc_d2], axis=1).astype(np.float32)

    assert log_fbank_123.shape[0] == mfcc_39.shape[0], (
        f"Frame length mismatch: fbank={log_fbank_123.shape[0]} vs mfcc={mfcc_39.shape[0]}"
    )
    assert log_fbank_123.shape[1] == 123
    assert mfcc_39.shape[1] == 39

    return log_fbank_123, mfcc_39, wav, fs


def get_or_register_id(symbol: str, vocab: List[str], freeze: bool) -> int:
    try:
        return vocab.index(symbol)
    except ValueError:
        if freeze:
            raise ValueError(f"Unseen phoneme '{symbol}' encountered in frozen split.")
        vocab.append(symbol)
        return len(vocab) - 1


def parse_phn_file(
    phn_path: str,
    num_frames: int,
    step_samples: int,
    vocab_61: List[str],
    vocab_39: List[str],
    freeze_vocab: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """フレーム単位の61音素ID列および39音素ID列を返す"""
    frame_61 = np.zeros(num_frames, dtype=np.int64)
    frame_39 = np.zeros(num_frames, dtype=np.int64)

    with open(phn_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter=' ')
        for row in reader:
            row = [x for x in row if x != '']
            if len(row) < 3:
                continue
            k_start = int(row[0]) // step_samples
            k_end = int(row[1]) // step_samples
            phn = row[2].strip().lower()

            id_61 = get_or_register_id(phn, vocab_61, freeze=freeze_vocab)
            mapped = PHONEME_REDUCTION_TABLE.get(phn, phn)
            id_39 = get_or_register_id(mapped, vocab_39, freeze=freeze_vocab)

            frame_61[k_start:k_end] = id_61
            frame_39[k_start:k_end] = id_39

    return frame_61, frame_39


def parse_txt_file(txt_path: str) -> Tuple[int, int, str]:
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                return int(parts[0]), int(parts[1]), ' '.join(parts[2:])
    raise ValueError(f"Invalid or empty txt file: {txt_path}")


def collapse_to_ctc_targets(frame_labels: np.ndarray) -> np.ndarray:
    """連続する同一音素IDを1つに畳み込み、CTC用ターゲット系列を生成する"""
    return np.asarray([k for k, _ in groupby(frame_labels.tolist())], dtype=np.int64)


# =============================================================================
# 3. メイン前処理パイプライン
# =============================================================================
def preprocess_timit(
    raw_dir: str,
    out_dir: str,
    tmp_dir: str,
    exclude_sa: bool = True,
    normalize: bool = True,
    save_wav: bool = False,
) -> None:
    sampling_rate = 16000
    winlen = 0.025
    winstep = 0.010
    preemph = 0.97
    n_filter_bank = 40
    n_mfcc = 13
    delta_n = 2
    step_samples = int(round(winstep * sampling_rate))  # 160 samples

    splits = [
        ('train', 'train'),
        ('test', 'develop'),
        ('test', 'test'),
    ]
    drs = [f'dr{i}' for i in range(1, 9)]

    # ID 0 を無音 ('h#' / 'sil') に固定
    vocab_61: List[str] = ['h#']
    vocab_39: List[str] = ['sil']

    fbank_mean = None
    fbank_std = None
    mfcc_mean = None
    mfcc_std = None

    split_counts: Dict[str, int] = {}
    os.makedirs(out_dir, exist_ok=True)

    for src_split, tgt_split in splits:
        print(f"\n[Processing split: {tgt_split} (source: {src_split})]")
        src_dir = resolve_entry_case_insensitive(raw_dir, src_split)
        freeze_vocab = (tgt_split != 'train')

        fbank_list: List[np.ndarray] = []
        mfcc_list: List[np.ndarray] = []
        phn61_list: List[np.ndarray] = []
        phn39_list: List[np.ndarray] = []
        ctc61_list: List[np.ndarray] = []
        ctc39_list: List[np.ndarray] = []
        meta_list: List[Dict] = []
        wav_list: List[np.ndarray] = []

        for dr in drs:
            dr_path = resolve_entry_case_insensitive(src_dir, dr)
            speakers = sorted(
                d for d in os.listdir(dr_path) if os.path.isdir(os.path.join(dr_path, d))
            )

            selected_speakers = []
            for spk in speakers:
                spk_ref = f"{dr.lower()}/{spk.lower()}"
                if tgt_split == 'train':
                    selected_speakers.append(spk)
                elif tgt_split == 'develop' and spk_ref in DEVELOP_SELECTION:
                    selected_speakers.append(spk)
                elif tgt_split == 'test' and spk_ref in CORE_TEST_SELECTION:
                    selected_speakers.append(spk)

            dr_file_count = 0
            for spk in selected_speakers:
                spk_path = os.path.join(dr_path, spk)
                for wav_f, phn_f, _wrd_f, txt_f in get_speaker_file_tuples(spk_path, exclude_sa=exclude_sa):
                    wav_path = os.path.join(spk_path, wav_f)
                    phn_path = os.path.join(spk_path, phn_f)
                    txt_path = os.path.join(spk_path, txt_f)

                    sample_start, sample_end, text = parse_txt_file(txt_path)
                    fb_123, mc_39, wav, fs = extract_acoustic_features(
                        wav_path=wav_path,
                        tmp_dir=tmp_dir,
                        n_filter_bank=n_filter_bank,
                        n_mfcc=n_mfcc,
                        winlen=winlen,
                        winstep=winstep,
                        preemph=preemph,
                        delta_n=delta_n,
                    )
                    if fs != sampling_rate:
                        raise ValueError(f"Expected {sampling_rate} Hz, got {fs} Hz in {wav_path}")

                    num_frames = fb_123.shape[0]
                    frame_61, frame_39 = parse_phn_file(
                        phn_path=phn_path,
                        num_frames=num_frames,
                        step_samples=step_samples,
                        vocab_61=vocab_61,
                        vocab_39=vocab_39,
                        freeze_vocab=freeze_vocab,
                    )
                    ctc_61 = collapse_to_ctc_targets(frame_61)
                    ctc_39 = collapse_to_ctc_targets(frame_39)

                    fbank_list.append(fb_123)
                    mfcc_list.append(mc_39)
                    phn61_list.append(frame_61)
                    phn39_list.append(frame_39)
                    ctc61_list.append(ctc_61)
                    ctc39_list.append(ctc_39)
                    meta_list.append({
                        'dr': dr.lower(),
                        'speaker': spk.lower(),
                        'wav_file': wav_f,
                        'sample_start': sample_start,
                        'sample_end': sample_end,
                        'duration_sec': (sample_end - sample_start) / sampling_rate,
                        'num_frames': num_frames,
                        'text': text,
                    })
                    if save_wav:
                        wav_list.append(wav)
                    dr_file_count += 1

            print(f"  {dr}: {len(selected_speakers):2d} speakers, {dr_file_count:4d} utterances")

        split_counts[tgt_split] = len(fbank_list)
        print(f"  -> Total {tgt_split} utterances: {split_counts[tgt_split]}")

        assert len(vocab_61) == 61, f"Expected 61 phonemes, found {len(vocab_61)}"
        assert len(vocab_39) == 39, f"Expected 39 reduced phonemes, found {len(vocab_39)}"

        # 訓練セットの統計量による Z-score 標準化
        if normalize:
            if tgt_split == 'train':
                concat_fb = np.concatenate(fbank_list, axis=0)
                fbank_mean = concat_fb.mean(axis=0).astype(np.float32)
                fbank_std = np.maximum(concat_fb.std(axis=0), 1e-10).astype(np.float32)

                concat_mc = np.concatenate(mfcc_list, axis=0)
                mfcc_mean = concat_mc.mean(axis=0).astype(np.float32)
                mfcc_std = np.maximum(concat_mc.std(axis=0), 1e-10).astype(np.float32)

                np.savez(
                    os.path.join(out_dir, 'train_norm_stats.npz'),
                    fbank_mean=fbank_mean,
                    fbank_std=fbank_std,
                    mfcc_mean=mfcc_mean,
                    mfcc_std=mfcc_std,
                )

            assert fbank_mean is not None and fbank_std is not None
            assert mfcc_mean is not None and mfcc_std is not None
            fbank_list = [((x - fbank_mean) / fbank_std).astype(np.float32) for x in fbank_list]
            mfcc_list = [((x - mfcc_mean) / mfcc_std).astype(np.float32) for x in mfcc_list]

        # 各 split ディレクトリへ保存
        tgt_dir = os.path.join(out_dir, tgt_split)
        os.makedirs(tgt_dir, exist_ok=True)

        to_save = [
            ('filter_banks.pickle', fbank_list),
            ('mfccs.pickle', mfcc_list),
            ('phonems.pickle', phn61_list),
            ('reduced_phonems.pickle', phn39_list),
            ('ctc_phonems.pickle', ctc61_list),
            ('ctc_reduced_phonems.pickle', ctc39_list),
            ('metadata.pickle', meta_list),
        ]
        if save_wav:
            to_save.append(('wav.pickle', wav_list))

        for fname, obj in to_save:
            with open(os.path.join(tgt_dir, fname), 'wb') as f:
                pickle.dump(obj, f, protocol=4)

    # 61 -> 39 音素インデックス変換テーブルおよびメタ情報の保存
    phn61_to_39 = [
        vocab_39.index(PHONEME_REDUCTION_TABLE.get(p, p)) for p in vocab_61
    ]

    for fname, obj in [
        ('phonem_list.json', vocab_61),
        ('reduced_phonem_list.json', vocab_39),
        ('reduced_phn_index_mapping.json', phn61_to_39),
    ]:
        with open(os.path.join(out_dir, fname), 'w', encoding='utf-8') as f:
            json.dump(obj, f, indent=2)

    meta_payload = {
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'raw_dir': os.path.abspath(raw_dir),
        'exclude_sa': exclude_sa,
        'normalize_zscore_over_train': normalize,
        'sampling_rate': sampling_rate,
        'winlen_sec': winlen,
        'winstep_sec': winstep,
        'window_func': 'hamming',
        'preemph': preemph,
        'delta_n': delta_n,
        'features': {
            'fbank': {
                'file': 'filter_banks.pickle',
                'dim': 123,
                'description': '40 log-mel filterbank + 1 log-energy + delta + delta-delta',
            },
            'mfcc': {
                'file': 'mfccs.pickle',
                'dim': 39,
                'description': '13 MFCC (with log-energy) + delta + delta-delta',
            },
        },
        'num_phonemes_train': 61,
        'num_phonemes_eval': 39,
        'blank_id_61': 61,
        'blank_id_39': 39,
        'silence_id_61': 0,
        'silence_id_39': 0,
        'split_counts': split_counts,
    }
    with open(os.path.join(out_dir, 'preprocess_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta_payload, f, indent=2, ensure_ascii=False)

    print(f"\n[Done] Preprocessed TIMIT saved to: {os.path.abspath(out_dir)}")
    print(f"       Split counts: {split_counts}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess raw TIMIT dataset into 123-dim log-mel fbank & 39-dim MFCC.")
    parser.add_argument('--raw_dir', type=str, required=True, help='Path to raw TIMIT directory containing TRAIN and TEST')
    parser.add_argument('--out_dir', type=str, required=True, help='Output directory for processed dataset')
    parser.add_argument('--tmp_dir', type=str, default='/tmp/timit_processing', help='Temporary directory for SPHERE conversion')
    parser.add_argument('--include_sa', action='store_true', help='Include SA dialect sentences (default: excluded)')
    parser.add_argument('--no_normalize', action='store_true', help='Disable train-set Z-score normalization')
    parser.add_argument('--save_wav', action='store_true', help='Also save raw waveforms into wav.pickle')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    preprocess_timit(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        tmp_dir=args.tmp_dir,
        exclude_sa=not args.include_sa,
        normalize=not args.no_normalize,
        save_wav=args.save_wav,
    )
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage-2 CTC Readout Training & 39-Phoneme PER Evaluation Script for HP E-prop.

Loads a trained Stage-1 HP E-prop checkpoint, freezes the spiking network,
extracts frame-level representations directly from the model (default:
double-exponential filtered spikes `z_bar_bar` sampled at the last step of
each frame, i.e., after `frame_repeat_steps` = 5 steps), trains a Linear or
MLP CTC readout on 61 phonemes (+ blank=61), and evaluates 39-phoneme Phoneme
Error Rate (PER [%]) on develop and core test splits.

Extensions:
  - Multi-scale temporal EMA concatenation via `--ema_decays` (e.g. "0.0,0.5,0.85")
  - Overfitting controls for high-dimensional representations:
      `--input_dropout`, `--dropout`, `--weight_decay`,
      and SpecAugment-style time/feature masking during readout training
      (`--spec_time_mask_prob`, `--spec_time_mask_max_len`, `--spec_time_mask_num`,
       `--spec_feat_mask_prob`, `--spec_feat_mask_max_ratio`)
  - Pure CTC Prefix Beam Search (no LM) at final evaluation via `--beam_width` (> 1),
    reported alongside Greedy decoding for direct comparison.

Note on caching and `--ema_decay` / `--ema_decays`:
  Feature caches always store raw (pre-EMA) extracted representations.
  Temporal EMA smoothing is applied after loading or extracting the representations,
  allowing instant reuse of existing caches across different EMA settings.

Note on `--zero_w_top`:
  When `--zero_w_top` is enabled, all `w_top` matrices are zeroed out before
  feature extraction so that top-down predictions are disabled (`pred_k = 0`).
  Use a separate `--cache_path` (e.g., `cache_best_all_zbarbar_last_zeroWtop.pt`)
  so it does not collide with standard caches.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from itertools import groupby
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dataset import build_timit_dataloaders, load_phoneme_mappings
from model import HPEPropConfig, HPEPropNetwork


# =============================================================================
# 1. レーベンシュタイン距離 & CTC デコード (Greedy / Prefix Beam Search) / PER 計算
# =============================================================================
NEG_INF = -float("inf")


def _logsumexp2(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def levenshtein_distance(ref: Sequence[int], hyp: Sequence[int]) -> int:
    """2つの整数系列間のレーベンシュタイン距離（編集距離）を計算する"""
    n = len(ref)
    m = len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    curr = [0] * (m + 1)

    for i in range(1, n + 1):
        curr[0] = i
        r_i = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_i == hyp[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,         # deletion
                curr[j - 1] + 1,     # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev, curr = curr, prev

    return prev[m]


def ctc_greedy_decode(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor,
    blank_id: int,
) -> List[List[int]]:
    """
    log_probs: (T_max, B, C)
    input_lengths: (B,)
    各発話に対して argmax -> 連続重複除去 -> blank 除去 を行う。
    """
    preds = log_probs.argmax(dim=-1).transpose(0, 1).cpu().tolist()  # (B, T_max)
    lengths = input_lengths.cpu().tolist()
    decoded: List[List[int]] = []

    for seq, length in zip(preds, lengths):
        valid_seq = seq[: int(length)]
        collapsed = [k for k, _ in groupby(valid_seq) if k != blank_id]
        decoded.append(collapsed)

    return decoded


def ctc_prefix_beam_search_single(
    log_probs_np: np.ndarray,
    blank_id: int,
    beam_width: int = 10,
    top_k: Optional[int] = None,
) -> List[int]:
    """
    単一発話の log_probs_np (T, C) に対する言語モデルなし CTC Prefix Beam Search。
    各フレームで確率上位 top_k 個（blank 含む）の候補のみ展開して高速化する。
    """
    T, C = log_probs_np.shape
    if top_k is None:
        top_k = min(C, max(beam_width * 2, 10))
    else:
        top_k = min(C, max(2, top_k))

    # beam: Dict[prefix_tuple, Tuple[p_blank, p_non_blank]]
    beam: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, NEG_INF)}

    for t in range(T):
        lp_t = log_probs_np[t]
        if top_k < C:
            cand_idx = np.argpartition(lp_t, -top_k)[-top_k:]
            if blank_id not in cand_idx:
                cand_list = cand_idx.tolist() + [blank_id]
            else:
                cand_list = cand_idx.tolist()
        else:
            cand_list = list(range(C))

        next_beam: Dict[Tuple[int, ...], List[float]] = {}

        for prefix, (p_b, p_nb) in beam.items():
            p_total = _logsumexp2(p_b, p_nb)
            last_tok = prefix[-1] if prefix else -1

            for c in cand_list:
                p_c = float(lp_t[c])
                if c == blank_id:
                    entry = next_beam.get(prefix)
                    if entry is None:
                        next_beam[prefix] = [p_total + p_c, NEG_INF]
                    else:
                        entry[0] = _logsumexp2(entry[0], p_total + p_c)
                elif c == last_tok:
                    # 同一トークン継続 (non-blank -> non-blank は同じ prefix)
                    entry = next_beam.get(prefix)
                    if entry is None:
                        next_beam[prefix] = [NEG_INF, p_nb + p_c]
                    else:
                        entry[1] = _logsumexp2(entry[1], p_nb + p_c)

                    # blank を挟んだ同一トークン連続 (blank -> c で新しい prefix)
                    if p_b != NEG_INF:
                        new_prefix = prefix + (c,)
                        entry2 = next_beam.get(new_prefix)
                        if entry2 is None:
                            next_beam[new_prefix] = [NEG_INF, p_b + p_c]
                        else:
                            entry2[1] = _logsumexp2(entry2[1], p_b + p_c)
                else:
                    new_prefix = prefix + (c,)
                    entry = next_beam.get(new_prefix)
                    if entry is None:
                        next_beam[new_prefix] = [NEG_INF, p_total + p_c]
                    else:
                        entry[1] = _logsumexp2(entry[1], p_total + p_c)

        scored = sorted(
            next_beam.items(),
            key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]),
            reverse=True,
        )[:beam_width]
        beam = {k: (v[0], v[1]) for k, v in scored}

    best_prefix = max(beam.items(), key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]))[0]
    return list(best_prefix)


def ctc_beam_search_decode(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor,
    blank_id: int,
    beam_width: int = 10,
) -> List[List[int]]:
    """
    log_probs: (T_max, B, C)
    input_lengths: (B,)
    """
    if beam_width <= 1:
        return ctc_greedy_decode(log_probs, input_lengths, blank_id=blank_id)

    lp_batch = log_probs.transpose(0, 1).detach().cpu().numpy()  # (B, T_max, C)
    lengths = input_lengths.detach().cpu().tolist()
    decoded: List[List[int]] = []
    for lp_seq, length in zip(lp_batch, lengths):
        decoded.append(
            ctc_prefix_beam_search_single(
                lp_seq[: int(length)],
                blank_id=blank_id,
                beam_width=beam_width,
            )
        )
    return decoded


def compute_per_39(
    hyp_61_list: List[List[int]],
    ref_61_list: List[List[int]],
    phn61_to_39: np.ndarray,
) -> Tuple[float, int, int]:
    """
    61音素の予測列・正解列をそれぞれ 39音素 ID 列へ写像し、コーパス全体の PER [%] を返す。
    Returns:
        (per_percent, total_edits, total_ref_tokens)
    """
    total_edits = 0
    total_ref = 0

    for hyp_61, ref_61 in zip(hyp_61_list, ref_61_list):
        hyp_39 = [int(phn61_to_39[p]) for p in hyp_61]
        ref_39 = [int(phn61_to_39[p]) for p in ref_61]
        total_edits += levenshtein_distance(ref_39, hyp_39)
        total_ref += len(ref_39)

    per = (100.0 * total_edits / max(1, total_ref))
    return per, total_edits, total_ref


# =============================================================================
# 2. 抽出済み特徴量用の軽量 Dataset & Collate Fn
# =============================================================================
class CachedFeatureDataset(Dataset):
    """凍結モデルから抽出したフレーム単位特徴量 (T_i, D) と CTC ターゲット (L_i,) を保持する Dataset"""

    def __init__(self, features: List[torch.Tensor], targets: List[torch.Tensor]) -> None:
        assert len(features) == len(targets)
        self.features = features
        self.targets = targets

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.targets[idx]


def cached_collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    feats, tgts = zip(*batch)
    input_lengths = torch.tensor([f.size(0) for f in feats], dtype=torch.long)
    target_lengths = torch.tensor([t.size(0) for t in tgts], dtype=torch.long)

    padded_feats = nn.utils.rnn.pad_sequence(
        [f.to(torch.float32) for f in feats], batch_first=True, padding_value=0.0
    )
    concat_targets = torch.cat(tgts, dim=0)

    return {
        "features": padded_feats,
        "input_lengths": input_lengths,
        "ctc_targets": concat_targets,
        "target_lengths": target_lengths,
    }


# =============================================================================
# 3. 特徴量抽出・マルチスケール EMA・SpecAugment ユーティリティ
# =============================================================================
def parse_layer_selection(layers_arg: str, n_layers: int) -> List[int]:
    """
    --layers 引数を 0-indexed の層インデックスリストに変換する。
      - "all"  -> [0, 1, ..., n_layers - 1]
      - "last" -> [n_layers - 1]
      - "1,3"  -> [0, 2]
    """
    val = layers_arg.strip().lower()
    if val == "all":
        return list(range(n_layers))
    if val == "last":
        return [n_layers - 1]

    indices: List[int] = []
    for tok in val.split(","):
        tok = tok.strip()
        if not tok:
            continue
        idx_1 = int(tok)
        if not (1 <= idx_1 <= n_layers):
            raise ValueError(f"Layer index {idx_1} out of range [1, {n_layers}].")
        indices.append(idx_1 - 1)

    if not indices:
        raise ValueError(f"Invalid --layers argument: '{layers_arg}'")
    return indices


def parse_ema_decays(ema_decays_arg: str, ema_decay_single: float) -> List[float]:
    """
    --ema_decays (例: "0.0,0.5,0.85") を優先し、未指定時は従来の --ema_decay へフォールバックする。
    """
    if ema_decays_arg.strip():
        decays: List[float] = []
        for tok in ema_decays_arg.split(","):
            tok = tok.strip()
            if not tok:
                continue
            val = float(tok)
            if not (0.0 <= val < 1.0):
                raise ValueError(f"Each ema_decay must be in [0.0, 1.0), got {val}.")
            decays.append(val)
        if not decays:
            raise ValueError(f"Invalid --ema_decays argument: '{ema_decays_arg}'")
        return decays

    if not (0.0 <= ema_decay_single < 1.0):
        raise ValueError(f"--ema_decay must be in [0.0, 1.0), got {ema_decay_single}.")
    return [ema_decay_single] if ema_decay_single > 0.0 else []


def apply_temporal_ema(x: torch.Tensor, decay: float) -> torch.Tensor:
    """フレーム列 (B, T, D) に対して因果的指数移動平均フィルタを適用する"""
    if decay <= 0.0:
        return x
    out = torch.empty_like(x)
    state = torch.zeros_like(x[:, 0, :])
    alpha = 1.0 - decay
    for t in range(x.size(1)):
        state = decay * state + alpha * x[:, t, :]
        out[:, t, :] = state
    return out


def apply_multiscale_ema_to_feature_list(
    feats: List[torch.Tensor],
    decays: Sequence[float],
    cache_dtype: torch.dtype,
) -> List[torch.Tensor]:
    """
    発話ごとのフレーム表現リスト [(T_i, D), ...] に対して、指定された複数時定数 decays の
    因果的 EMA をそれぞれ適用し、特徴次元方向へ連結した [(T_i, D * len(decays)), ...] を返す。
    メモリ消費を抑えるため要素ごとに順次置き換える。
    """
    if not decays:
        return feats
    for i in range(len(feats)):
        f_32 = feats[i].to(torch.float32).unsqueeze(0)  # (1, T, D)
        parts = [
            (f_32 if d <= 0.0 else apply_temporal_ema(f_32, decay=d)).squeeze(0)
            for d in decays
        ]
        f_cat = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        feats[i] = f_cat.to(cache_dtype)
    return feats


def apply_readout_spec_augment(
    feats: torch.Tensor,
    input_lengths: torch.Tensor,
    time_mask_prob: float = 0.0,
    time_mask_max_len: int = 10,
    time_mask_num: int = 2,
    feat_mask_prob: float = 0.0,
    feat_mask_max_ratio: float = 0.15,
) -> torch.Tensor:
    """
    Stage-2 Readout 学習時のみに適用する SpecAugment 的な時間・特徴マスク正則化。
    feats: (B, T_max, D), input_lengths: (B,)
    """
    if time_mask_prob <= 0.0 and feat_mask_prob <= 0.0:
        return feats

    out = feats.clone()
    B, _T_max, D = out.shape
    lengths = input_lengths.tolist()

    if time_mask_prob > 0.0 and time_mask_max_len > 0 and time_mask_num > 0:
        for b in range(B):
            if float(torch.rand(1).item()) < time_mask_prob:
                T_valid = int(lengths[b])
                max_w = min(time_mask_max_len, max(1, T_valid // 5))
                if T_valid <= 2 or max_w < 1:
                    continue
                for _ in range(time_mask_num):
                    w = int(torch.randint(1, max_w + 1, (1,)).item())
                    t0 = int(torch.randint(0, max(1, T_valid - w + 1), (1,)).item())
                    out[b, t0 : t0 + w, :] = 0.0

    if feat_mask_prob > 0.0 and feat_mask_max_ratio > 0.0:
        max_f = max(1, int(round(D * feat_mask_max_ratio)))
        for b in range(B):
            if float(torch.rand(1).item()) < feat_mask_prob:
                w = int(torch.randint(1, max_f + 1, (1,)).item())
                f0 = int(torch.randint(0, max(1, D - w + 1), (1,)).item())
                out[b, :, f0 : f0 + w] = 0.0

    return out


@torch.no_grad()
def extract_split_representations(
    loader: DataLoader,
    model: Optional[HPEPropNetwork],
    layer_indices: Optional[List[int]],
    device: torch.device,
    rep_type: str = "z_bar_bar",
    frame_pool: str = "last",
    cache_fp16: bool = True,
    split_name: str = "train",
) -> Tuple[List[torch.Tensor], List[torch.Tensor], Dict[str, float]]:
    """
    1 split 分の発話すべてに対して、凍結 HP E-prop（または生入力）から
    フレーム単位表現 (T_i, D) と CTC ターゲット (L_i,) を直接抽出する。
    ※ キャッシュ再利用のため、ここでは生（pre-EMA）表現を返す。
    """
    feats_out: List[torch.Tensor] = []
    targets_out: List[torch.Tensor] = []

    use_model = model is not None
    repeat_steps = model.cfg.frame_repeat_steps if model is not None else 1
    n_layers = model.n_layers if model is not None else 0
    cache_dtype = torch.float16 if cache_fp16 else torch.float32

    if rep_type not in ("z_bar_bar", "spikes"):
        raise ValueError(f"Unsupported rep_type: '{rep_type}'. Choose 'z_bar_bar' or 'spikes'.")
    if frame_pool not in ("last", "mean"):
        raise ValueError(f"Unsupported frame_pool: '{frame_pool}'. Choose 'last' or 'mean'.")

    want_z_bar_bar = (rep_type == "z_bar_bar")
    want_spikes = (rep_type == "spikes")

    sum_e0 = 0.0
    sum_fr = [0.0 for _ in range(n_layers)]
    num_batches = len(loader)
    t0 = time.time()

    for b_idx, batch in enumerate(loader, start=1):
        raw_feats = batch["features"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        input_lengths = batch["input_lengths"]
        ctc_targets = batch["ctc_targets"]
        target_lengths = batch["target_lengths"]

        bsz, t_max, _ = raw_feats.shape

        if use_model:
            assert model is not None and layer_indices is not None
            out = model.forward_batch(
                raw_feats,
                mask=mask,
                train=False,
                return_spikes=want_spikes,
                return_z_bar_bar=want_z_bar_bar,
            )
            sum_e0 += out["loss_e0"].item()
            for k in range(n_layers):
                sum_fr[k] += out[f"fr_l{k + 1}_hz"].item()

            # 各層の z_bar_bar (または spikes): (B, T_max * R, N_k) をフレーム単位へ集約
            pooled_layers: List[torch.Tensor] = []
            key_prefix = "z_bar_bar_l" if want_z_bar_bar else "spikes_l"
            for k in layer_indices:
                seq_rep = out[f"{key_prefix}{k + 1}"]  # (B, T_max * R, N_k)
                seq_reshaped = seq_rep.view(bsz, t_max, repeat_steps, -1)
                if frame_pool == "last":
                    frame_rep = seq_reshaped[:, :, -1, :]
                else:
                    frame_rep = seq_reshaped.mean(dim=2)
                pooled_layers.append(frame_rep)
            rep = torch.cat(pooled_layers, dim=-1)  # (B, T_max, D_sel)
        else:
            rep = raw_feats

        offset = 0
        for b in range(bsz):
            t_len = int(input_lengths[b].item())
            l_len = int(target_lengths[b].item())
            feats_out.append(rep[b, :t_len, :].detach().cpu().to(cache_dtype))
            targets_out.append(ctc_targets[offset : offset + l_len].detach().cpu().clone())
            offset += l_len

        if b_idx % 50 == 0 or b_idx == num_batches:
            elapsed = time.time() - t0
            print(f"  [Extract {split_name:7s}] {b_idx:04d}/{num_batches:04d} batches ({elapsed:.1f}s)")

    stats: Dict[str, float] = {
        "num_utterances": float(len(feats_out)),
        "feature_dim": float(feats_out[0].size(1)) if feats_out else 0.0,
        "extract_sec": time.time() - t0,
    }
    if use_model and num_batches > 0:
        assert model is not None
        stats["e0"] = sum_e0 / num_batches
        stats["tau_r"] = float(model.cfg.tau_r)
        stats["tau_d"] = float(model.cfg.tau_d)
        stats["dt"] = float(model.cfg.dt)
        for k in range(n_layers):
            stats[f"fr_l{k + 1}_hz"] = sum_fr[k] / num_batches

    return feats_out, targets_out, stats


# =============================================================================
# 4. CTC Readout モデル
# =============================================================================
class CTCReadout(nn.Module):
    """線形または 1隠れ層 MLP のフレーム単位 CTC リードアウト"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        readout_type: str = "linear",
        hidden_dim: int = 256,
        dropout: float = 0.2,
        input_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        in_drop = nn.Dropout(input_dropout) if input_dropout > 0.0 else nn.Identity()
        if readout_type == "linear":
            drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
            self.net = nn.Sequential(
                in_drop,
                drop,
                nn.Linear(in_dim, out_dim),
            )
        elif readout_type == "mlp":
            self.net = nn.Sequential(
                in_drop,
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
                nn.Linear(hidden_dim, out_dim),
            )
        else:
            raise ValueError(f"Unsupported readout_type: '{readout_type}'. Choose 'linear' or 'mlp'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =============================================================================
# 5. 学習・評価ループ & プロット
# =============================================================================
@torch.no_grad()
def evaluate_readout(
    readout: nn.Module,
    loader: DataLoader,
    ctc_loss_fn: nn.CTCLoss,
    blank_id: int,
    phn61_to_39: np.ndarray,
    device: torch.device,
    beam_width: int = 1,
) -> Dict[str, float]:
    readout.eval()
    total_loss = 0.0
    num_batches = 0
    all_hyps: List[List[int]] = []
    all_refs: List[List[int]] = []

    for batch in loader:
        feats = batch["features"].to(device, non_blocking=True)
        input_lengths = batch["input_lengths"].to(device, non_blocking=True)
        ctc_targets = batch["ctc_targets"].to(device, non_blocking=True)
        target_lengths = batch["target_lengths"].to(device, non_blocking=True)

        logits = readout(feats)  # (B, T, C)
        log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)  # (T, B, C)
        loss = ctc_loss_fn(log_probs, ctc_targets, input_lengths, target_lengths)

        total_loss += loss.item()
        num_batches += 1

        if beam_width > 1:
            hyps = ctc_beam_search_decode(log_probs, input_lengths, blank_id=blank_id, beam_width=beam_width)
        else:
            hyps = ctc_greedy_decode(log_probs, input_lengths, blank_id=blank_id)
        all_hyps.extend(hyps)

        tgts_cpu = batch["ctc_targets"].tolist()
        tlen_cpu = batch["target_lengths"].tolist()
        offset = 0
        for l_len in tlen_cpu:
            all_refs.append(tgts_cpu[offset : offset + l_len])
            offset += l_len

    per_39, total_edits, total_ref = compute_per_39(all_hyps, all_refs, phn61_to_39)
    return {
        "ctc_loss": total_loss / max(1, num_batches),
        "per_39": per_39,
        "total_edits": float(total_edits),
        "total_ref_phonemes": float(total_ref),
    }


def save_ctc_curves(history: Dict[str, List[float]], title: str, out_path: str) -> None:
    epochs = history["epoch"]
    if not epochs:
        return

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    axes[0].plot(epochs, history["train_ctc_loss"], marker="o", markersize=3, label="Train CTC Loss")
    axes[0].plot(epochs, history["dev_ctc_loss"], marker="s", markersize=3, linestyle="--", label="Dev CTC Loss")
    axes[0].set_ylabel("CTC Loss")
    axes[0].set_title(title)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["dev_per_39"], marker="s", markersize=3, color="tab:red", label="Dev PER (39 phn) [%]")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("PER [%]")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    default_cfg = HPEPropConfig()
    parser = argparse.ArgumentParser(description="Stage-2 CTC readout training & 39-phoneme PER evaluation.")

    # モデル・データソース設定
    parser.add_argument("--checkpoint", type=str, default="", help="Path to Stage-1 checkpoint (.pt)")
    parser.add_argument(
        "--timit_dir",
        type=str,
        default="",
        help="Processed TIMIT directory (defaults to checkpoint config or HPEPropConfig default)",
    )
    parser.add_argument("--feature_type", type=str, default="fbank", choices=["mfcc", "fbank"])
    parser.add_argument(
        "--layers",
        type=str,
        default="all",
        help="Layers to read out: 'all', 'last', 'raw' (input baseline), or comma-separated 1-based indices e.g. '1,2'",
    )
    parser.add_argument("--untrained", action="store_true", help="Use randomly initialized HP E-prop (ablation baseline)")
    parser.add_argument(
        "--zero_w_top",
        action="store_true",
        help="Zero out all W_top matrices during feature extraction to isolate feedforward/recurrent weights",
    )
    parser.add_argument("--n_layers", type=int, default=4, help="Used only when --untrained without --checkpoint")
    parser.add_argument("--n_hidden", type=int, default=256, help="Used only when --untrained without --checkpoint")
    parser.add_argument("--input_scale", type=float, default=1.0, help="Used only when --untrained without --checkpoint")

    # 特徴量抽出・キャッシュ・マルチスケール EMA 設定
    parser.add_argument(
        "--rep_type",
        type=str,
        default="z_bar_bar",
        choices=["z_bar_bar", "spikes"],
        help="Representation extracted directly from SNN: 'z_bar_bar' (double-exp filtered spikes) or 'spikes'",
    )
    parser.add_argument(
        "--frame_pool",
        type=str,
        default="last",
        choices=["last", "mean"],
        help="How to aggregate repeat_steps per frame: 'last' (value after 5 steps) or 'mean'",
    )
    parser.add_argument("--extract_batch_size", type=int, default=16, help="Batch size for representation extraction")
    parser.add_argument("--ema_decay", type=float, default=0.0, help="Single temporal EMA decay on frame features (0=off)")
    parser.add_argument(
        "--ema_decays",
        type=str,
        default="",
        help="Optional comma-separated multi-scale EMA decays to concatenate, e.g. '0.0,0.5,0.85' (overrides --ema_decay)",
    )
    parser.add_argument("--standardize_rep", action="store_true", help="Z-score standardize extracted features over train set")
    parser.add_argument("--cache_path", type=str, default="", help="Optional .pt file to save/load extracted features")
    parser.add_argument("--no_fp16_cache", action="store_true", help="Keep cached features in float32 instead of float16")

    # CTC リードアウト学習・正則化・デコード設定
    parser.add_argument("--readout_type", type=str, default="mlp", choices=["linear", "mlp"])
    parser.add_argument("--readout_hidden", type=int, default=256, help="Hidden dim when --readout_type mlp")
    parser.add_argument("--input_dropout", type=float, default=0.0, help="Dropout applied to input representation")
    parser.add_argument("--dropout", type=float, default=0.2, help="Hidden dropout (or linear dropout)")
    parser.add_argument("--spec_time_mask_prob", type=float, default=0.0, help="Prob of applying time masks per utterance in Stage-2")
    parser.add_argument("--spec_time_mask_max_len", type=int, default=10, help="Max width [frames] per time mask in Stage-2")
    parser.add_argument("--spec_time_mask_num", type=int, default=2, help="Number of time masks when applied in Stage-2")
    parser.add_argument("--spec_feat_mask_prob", type=float, default=0.0, help="Prob of applying feature mask per utterance in Stage-2")
    parser.add_argument("--spec_feat_mask_max_ratio", type=float, default=0.15, help="Max ratio of feature dims masked in Stage-2")
    parser.add_argument("--beam_width", type=int, default=1, help="CTC Prefix Beam Search width for final eval (1=greedy only, e.g. 10)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for CTC readout training")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--lr_patience", type=int, default=5, help="ReduceLROnPlateau patience (0=disabled)")
    parser.add_argument("--lr_factor", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)

    # 出力先
    parser.add_argument("--out_dir", type=str, default="", help="Output directory for evaluation results")
    parser.add_argument("--device", type=str, default=default_cfg.device)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    is_raw_baseline = (args.layers.strip().lower() == "raw")
    ema_decays = parse_ema_decays(args.ema_decays, args.ema_decay)

    # --- 1. Stage-1 モデルと設定のロード ---
    hp_model: Optional[HPEPropNetwork] = None
    hp_cfg: Optional[HPEPropConfig] = None
    layer_indices: Optional[List[int]] = None
    ckpt_epoch: Optional[int] = None

    if not is_raw_baseline:
        if args.checkpoint:
            ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
            hp_cfg = HPEPropConfig.from_dict(ckpt["config"], device=str(device))
            ckpt_epoch = int(ckpt.get("epoch", -1))
            hp_model = HPEPropNetwork(hp_cfg).to(device)
            if not args.untrained:
                hp_model.load_state_dict(ckpt["model_state_dict"])
                print(f"[Loaded checkpoint] {args.checkpoint} (epoch={ckpt_epoch})")
            else:
                print(f"[Untrained mode] Initialized random HP E-prop with config from {args.checkpoint}")
        elif args.untrained:
            hp_cfg = HPEPropConfig(
                processed_timit_dir=args.timit_dir or HPEPropConfig().processed_timit_dir,
                feature_type=args.feature_type,
                input_scale=args.input_scale,
                n_layers=args.n_layers,
                n_hidden=args.n_hidden,
                seed=args.seed,
                device=str(device),
            )
            hp_model = HPEPropNetwork(hp_cfg).to(device)
            print(f"[Untrained mode] Initialized random {hp_cfg.n_layers}L HP E-prop (sizes={hp_cfg.layer_sizes})")
        else:
            raise ValueError("Specify --checkpoint, or use --layers raw / --untrained.")

        if args.zero_w_top:
            with torch.no_grad():
                for w in hp_model.w_top:
                    w.zero_()
            print("[Ablation] Zeroed out all model.w_top matrices (pred_k = 0) during feature extraction.")

        hp_model.eval()
        for p in hp_model.parameters():
            p.requires_grad_(False)
        layer_indices = parse_layer_selection(args.layers, hp_model.n_layers)

    timit_dir = args.timit_dir or (hp_cfg.processed_timit_dir if hp_cfg is not None else HPEPropConfig().processed_timit_dir)
    feature_type = hp_cfg.feature_type if hp_cfg is not None else args.feature_type

    # 出力ディレクトリの決定
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if is_raw_baseline:
        tag = f"layers-raw_{args.readout_type}"
    else:
        tag = f"layers-{args.layers.replace(',', '_')}_{args.rep_type}-{args.frame_pool}_{args.readout_type}"
    if len(ema_decays) == 1:
        tag = f"{tag}_ema{ema_decays[0]:g}"
    elif len(ema_decays) > 1:
        tag = f"{tag}_mema{'-'.join(f'{d:g}' for d in ema_decays)}"
    if args.input_dropout > 0.0:
        tag = f"{tag}_idrop{args.input_dropout:g}"
    if args.spec_time_mask_prob > 0.0 or args.spec_feat_mask_prob > 0.0:
        tag = f"{tag}_specaug"
    if args.zero_w_top and not is_raw_baseline:
        tag = f"{tag}_zeroWtop"
    if args.untrained:
        tag = f"untrained_{tag}"
    if args.out_dir:
        out_dir = args.out_dir
    elif args.checkpoint:
        ckpt_dir = os.path.dirname(os.path.abspath(args.checkpoint))
        out_dir = os.path.join(ckpt_dir, "ctc_eval", f"{tag}_{run_ts}")
    else:
        out_dir = os.path.join("./runs/ctc_eval", f"{tag}_{run_ts}")
    os.makedirs(out_dir, exist_ok=True)

    # 音素マッピング読み込み (61学習 / 39評価)
    mappings = load_phoneme_mappings(timit_dir)
    num_classes_61 = mappings["num_classes_61"]  # 61
    blank_id = mappings["blank_id_61"]           # 61
    phn61_to_39 = mappings["phn61_to_39"]        # shape=(61,)
    out_dim = num_classes_61 + 1                 # 62

    cache_dtype = torch.float32 if args.no_fp16_cache else torch.float16

    # --- 2. 特徴量抽出 (またはキャッシュ読み込み) ---
    if args.cache_path and os.path.isfile(args.cache_path):
        print(f"[Loading cached representations] {args.cache_path}")
        cached = torch.load(args.cache_path, map_location="cpu", weights_only=False)
        tr_feats, tr_tgts, tr_stats = cached["train"]
        dv_feats, dv_tgts, dv_stats = cached["develop"]
        te_feats, te_tgts, te_stats = cached["test"]
    else:
        desc = (
            f"raw {feature_type}"
            if is_raw_baseline
            else f"layers={args.layers}, rep_type={args.rep_type}, frame_pool={args.frame_pool}, zero_w_top={args.zero_w_top}"
        )
        print(f"\n=== Extracting representations ({desc}) ===")
        raw_train_loader, raw_dev_loader, raw_test_loader = build_timit_dataloaders(
            processed_dir=timit_dir,
            feature_type=feature_type,
            batch_size=args.extract_batch_size,
            eval_batch_size=args.extract_batch_size,
            pin_memory=(device.type == "cuda"),
        )
        raw_train_eval_loader = DataLoader(
            raw_train_loader.dataset,
            batch_size=args.extract_batch_size,
            shuffle=False,
            collate_fn=raw_train_loader.collate_fn,
            pin_memory=(device.type == "cuda"),
        )

        tr_feats, tr_tgts, tr_stats = extract_split_representations(
            raw_train_eval_loader,
            hp_model,
            layer_indices,
            device,
            rep_type=args.rep_type,
            frame_pool=args.frame_pool,
            cache_fp16=(not args.no_fp16_cache),
            split_name="train",
        )
        dv_feats, dv_tgts, dv_stats = extract_split_representations(
            raw_dev_loader,
            hp_model,
            layer_indices,
            device,
            rep_type=args.rep_type,
            frame_pool=args.frame_pool,
            cache_fp16=(not args.no_fp16_cache),
            split_name="develop",
        )
        te_feats, te_tgts, te_stats = extract_split_representations(
            raw_test_loader,
            hp_model,
            layer_indices,
            device,
            rep_type=args.rep_type,
            frame_pool=args.frame_pool,
            cache_fp16=(not args.no_fp16_cache),
            split_name="test",
        )

        if args.cache_path:
            os.makedirs(os.path.dirname(os.path.abspath(args.cache_path)), exist_ok=True)
            torch.save(
                {
                    "train": (tr_feats, tr_tgts, tr_stats),
                    "develop": (dv_feats, dv_tgts, dv_stats),
                    "test": (te_feats, te_tgts, te_stats),
                },
                args.cache_path,
            )
            print(f"[Saved feature cache] {args.cache_path}")

    # 時間方向 EMA / マルチスケール EMA 平滑化 (キャッシュ読み込み後・新規抽出後の両方に一貫適用)
    if ema_decays:
        t_ema = time.time()
        print(f"[Applying temporal EMA smoothing to representations (decays={ema_decays})]")
        tr_feats = apply_multiscale_ema_to_feature_list(tr_feats, ema_decays, cache_dtype)
        dv_feats = apply_multiscale_ema_to_feature_list(dv_feats, ema_decays, cache_dtype)
        te_feats = apply_multiscale_ema_to_feature_list(te_feats, ema_decays, cache_dtype)
        print(f"  [EMA finished in {time.time() - t_ema:.1f}s]")

    # オプション: 抽出済み表現の train 基準 Z-score 標準化 (省メモリ・ストリーミング集計版)
    if args.standardize_rep:
        print("[Standardizing extracted representations using train statistics (streaming)]")
        dim_std = int(tr_feats[0].size(1))
        total_frames = 0
        sum_x = torch.zeros((1, dim_std), dtype=torch.float64)
        sum_x2 = torch.zeros((1, dim_std), dtype=torch.float64)
        for f in tr_feats:
            f64 = f.to(torch.float64)
            total_frames += f64.size(0)
            sum_x.add_(f64.sum(dim=0, keepdim=True))
            sum_x2.add_(f64.pow(2).sum(dim=0, keepdim=True))
        mean_64 = sum_x / max(1, total_frames)
        var_64 = (sum_x2 / max(1, total_frames) - mean_64.pow(2)).clamp(min=1e-12)
        rep_mean = mean_64.to(torch.float32)
        rep_std = var_64.sqrt().to(torch.float32).clamp(min=1e-6)
        for split_feats in (tr_feats, dv_feats, te_feats):
            for i in range(len(split_feats)):
                f32 = split_feats[i].to(torch.float32)
                f32.sub_(rep_mean).div_(rep_std)
                split_feats[i] = f32.to(cache_dtype)

    rep_dim = int(tr_feats[0].size(1))
    print(
        f"Representation dim: {rep_dim} | Output classes: {out_dim} (61 phonemes + blank={blank_id}) | "
        f"in_drop={args.input_dropout:g}, drop={args.dropout:g}, wd={args.weight_decay:g}, "
        f"spec_t={args.spec_time_mask_prob:g}, spec_f={args.spec_feat_mask_prob:g}, beam={args.beam_width}"
    )

    # --- 3. CTC Readout の DataLoader & 学習準備 ---
    g = torch.Generator()
    g.manual_seed(args.seed)

    tr_loader = DataLoader(
        CachedFeatureDataset(tr_feats, tr_tgts),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=cached_collate_fn,
        generator=g,
    )
    dv_loader = DataLoader(
        CachedFeatureDataset(dv_feats, dv_tgts),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=cached_collate_fn,
    )
    te_loader = DataLoader(
        CachedFeatureDataset(te_feats, te_tgts),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=cached_collate_fn,
    )

    readout = CTCReadout(
        in_dim=rep_dim,
        out_dim=out_dim,
        readout_type=args.readout_type,
        hidden_dim=args.readout_hidden,
        dropout=args.dropout,
        input_dropout=args.input_dropout,
    ).to(device)

    ctc_loss_fn = nn.CTCLoss(blank=blank_id, zero_infinity=True)
    optimizer = torch.optim.AdamW(readout.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=args.lr_factor, patience=args.lr_patience
        )
        if args.lr_patience > 0
        else None
    )

    history: Dict[str, List[float]] = {
        "epoch": [],
        "lr": [],
        "train_ctc_loss": [],
        "dev_ctc_loss": [],
        "dev_per_39": [],
    }

    best_dev_per = float("inf")
    best_epoch = -1
    best_readout_path = os.path.join(out_dir, "best_readout.pt")

    print(f"\n=== Training CTC Readout ({args.readout_type}, dim={rep_dim}->{out_dim}) ===")
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        readout.train()
        tr_loss_sum = 0.0
        n_tr_batches = 0

        for batch in tr_loader:
            feats = batch["features"].to(device, non_blocking=True)
            input_lengths = batch["input_lengths"].to(device, non_blocking=True)
            ctc_targets = batch["ctc_targets"].to(device, non_blocking=True)
            target_lengths = batch["target_lengths"].to(device, non_blocking=True)

            if args.spec_time_mask_prob > 0.0 or args.spec_feat_mask_prob > 0.0:
                feats = apply_readout_spec_augment(
                    feats,
                    batch["input_lengths"],
                    time_mask_prob=args.spec_time_mask_prob,
                    time_mask_max_len=args.spec_time_mask_max_len,
                    time_mask_num=args.spec_time_mask_num,
                    feat_mask_prob=args.spec_feat_mask_prob,
                    feat_mask_max_ratio=args.spec_feat_mask_max_ratio,
                )

            optimizer.zero_grad()
            logits = readout(feats)
            log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)
            loss = ctc_loss_fn(log_probs, ctc_targets, input_lengths, target_lengths)
            loss.backward()

            if args.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(readout.parameters(), args.grad_clip)
            optimizer.step()

            tr_loss_sum += loss.item()
            n_tr_batches += 1

        tr_loss = tr_loss_sum / max(1, n_tr_batches)
        dev_metrics = evaluate_readout(
            readout, dv_loader, ctc_loss_fn, blank_id, phn61_to_39, device, beam_width=1
        )
        curr_lr = optimizer.param_groups[0]["lr"]

        if scheduler is not None:
            scheduler.step(dev_metrics["per_39"])

        history["epoch"].append(float(epoch))
        history["lr"].append(float(curr_lr))
        history["train_ctc_loss"].append(tr_loss)
        history["dev_ctc_loss"].append(dev_metrics["ctc_loss"])
        history["dev_per_39"].append(dev_metrics["per_39"])

        is_best = dev_metrics["per_39"] < best_dev_per
        if is_best:
            best_dev_per = dev_metrics["per_39"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "dev_per_39": best_dev_per,
                    "readout_state_dict": readout.state_dict(),
                    "in_dim": rep_dim,
                    "out_dim": out_dim,
                    "readout_type": args.readout_type,
                    "readout_hidden": args.readout_hidden,
                    "dropout": args.dropout,
                    "input_dropout": args.input_dropout,
                },
                best_readout_path,
            )

        ep_sec = time.time() - t_ep
        mark = " [BEST]" if is_best else ""
        print(
            f"  Epoch {epoch:03d}/{args.epochs:03d} ({ep_sec:.1f}s, lr={curr_lr:.2e}) | "
            f"Train Loss: {tr_loss:.4f} | Dev Loss: {dev_metrics['ctc_loss']:.4f} | "
            f"Dev PER(39): {dev_metrics['per_39']:.2f}%{mark}"
        )

    # --- 4. ベストリードアウトで Core Test セットを最終評価 (Greedy + オプションで Beam Search) ---
    best_ckpt = torch.load(best_readout_path, map_location=device, weights_only=False)
    readout.load_state_dict(best_ckpt["readout_state_dict"])

    final_dev = evaluate_readout(readout, dv_loader, ctc_loss_fn, blank_id, phn61_to_39, device, beam_width=1)
    final_test = evaluate_readout(readout, te_loader, ctc_loss_fn, blank_id, phn61_to_39, device, beam_width=1)

    print("\n=== Final Evaluation (Best Dev Checkpoint | Greedy) ===")
    print(f"  Best Epoch        : {best_epoch}")
    print(f"  Develop PER (39)  : {final_dev['per_39']:.2f}% (CTC Loss: {final_dev['ctc_loss']:.4f})")
    print(f"  Core Test PER (39): {final_test['per_39']:.2f}% (CTC Loss: {final_test['ctc_loss']:.4f})")

    final_dev_beam: Optional[Dict[str, float]] = None
    final_test_beam: Optional[Dict[str, float]] = None
    if args.beam_width > 1:
        t_bm = time.time()
        final_dev_beam = evaluate_readout(
            readout, dv_loader, ctc_loss_fn, blank_id, phn61_to_39, device, beam_width=args.beam_width
        )
        final_test_beam = evaluate_readout(
            readout, te_loader, ctc_loss_fn, blank_id, phn61_to_39, device, beam_width=args.beam_width
        )
        print(
            f"\n=== Final Evaluation (Best Dev Checkpoint | CTC Prefix Beam Search, width={args.beam_width}, "
            f"{time.time() - t_bm:.1f}s) ==="
        )
        print(
            f"  Develop PER (39)  : {final_dev_beam['per_39']:.2f}% "
            f"(Delta vs Greedy: {final_dev_beam['per_39'] - final_dev['per_39']:+.2f} pt)"
        )
        print(
            f"  Core Test PER (39): {final_test_beam['per_39']:.2f}% "
            f"(Delta vs Greedy: {final_test_beam['per_39'] - final_test['per_39']:+.2f} pt)"
        )

    results_payload: Dict[str, Any] = {
        "timestamp": run_ts,
        "command": " ".join(sys.argv),
        "checkpoint": os.path.abspath(args.checkpoint) if args.checkpoint else "",
        "checkpoint_epoch": ckpt_epoch,
        "untrained": args.untrained,
        "zero_w_top": args.zero_w_top,
        "timit_dir": os.path.abspath(timit_dir),
        "feature_type": feature_type,
        "layers": args.layers,
        "rep_type": "raw" if is_raw_baseline else args.rep_type,
        "frame_pool": "none" if is_raw_baseline else args.frame_pool,
        "representation_dim": rep_dim,
        "ema_decay": args.ema_decay,
        "ema_decays": ema_decays,
        "standardize_rep": args.standardize_rep,
        "readout_type": args.readout_type,
        "readout_hidden": args.readout_hidden,
        "input_dropout": args.input_dropout,
        "dropout": args.dropout,
        "spec_time_mask_prob": args.spec_time_mask_prob,
        "spec_time_mask_max_len": args.spec_time_mask_max_len,
        "spec_time_mask_num": args.spec_time_mask_num,
        "spec_feat_mask_prob": args.spec_feat_mask_prob,
        "spec_feat_mask_max_ratio": args.spec_feat_mask_max_ratio,
        "beam_width": args.beam_width,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "extract_stats": {
            "train": tr_stats,
            "develop": dv_stats,
            "test": te_stats,
        },
        "best_epoch": best_epoch,
        "develop": final_dev,
        "test": final_test,
        "develop_beam": final_dev_beam,
        "test_beam": final_test_beam,
        "history": history,
    }

    with open(os.path.join(out_dir, "eval_results.json"), "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2, ensure_ascii=False)

    title_per = final_test_beam["per_39"] if final_test_beam is not None else final_test["per_39"]
    save_ctc_curves(
        history,
        title=f"CTC Readout ({tag}) | Test PER(39): {title_per:.2f}%",
        out_path=os.path.join(out_dir, "ctc_curves.png"),
    )
    print(f"[Saved evaluation results] {out_dir}")


if __name__ == "__main__":
    main()
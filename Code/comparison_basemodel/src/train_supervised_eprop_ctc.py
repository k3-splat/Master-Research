#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
High-Accuracy Supervised Sequence-Level CTC E-prop LSNN Baseline
(following Bellec et al., 2020, Nature Communications, Fig. 2c &
`eligibility_propagation-master/Figure_2_TIMIT/solve_timit_with_ctc_in_tensorflow.py`).

Supports both:
  - Bidirectional 3-layer LSNN (default: 400 FW + 400 BW = 800/layer, 2,400 neurons total,
    dense recurrent weights, 90% ALIF, tau_mem=20ms, tau_alif=500ms, ref=2ms,
    concatenated all-layer CTC readout `loss_from_all_layers=True`) to establish
    the high-accuracy SNN ECoG ceiling.
  - Unidirectional (strictly causal) LSNN via `--unidirectional` for direct
    causality-matched ablations against HCP E-prop.

Optimization uses exact neuron-local vector-adjoint e-prop summation:
  - Mathematically identical (~1e-7 float32 rounding) to forward 3D EligibilityTrace2D
    accumulation + double-exponential filter + utterance-level firing-rate regularization.
  - Strictly local: NO BPTT across recurrent weights and NO inter-layer backprop.

Usage:
    python3 Code/comparison_basemodel/src/train_supervised_eprop_ctc.py \
        --timit_dir Code/HP_E-prop/data/processed/timit_v1 \
        --hpeprop_dir Code/HP_E-prop \
        --save_dir Code/comparison_basemodel/runs/bilsnn_ctc_3L800_timit_60ep \
        --n_layers 3 --n_hidden 400 --bidirectional --rec_sparsity 0.0 \
        --alif_ratio_min 0.9 --alif_ratio_max 0.9 \
        --tau_mem_min 20.0 --tau_mem_max 20.0 \
        --tau_alif_min 500.0 --tau_alif_max 500.0 \
        --refractory_ms 2.0 --readout_dropout 0.3 \
        --epochs 60 --batch_size 16 --lr 0.001 --lr_decay_every 15 --lr_decay 0.5 \
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import groupby
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


NEG_INF = -float("inf")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# 1. Config & Bi-LSNN Model Definition
# =============================================================================
@dataclass
class BiLSNNConfig:
    n_in: int = 123
    n_layers: int = 3
    n_hidden: int = 400                # per-direction neuron count
    bidirectional: bool = True
    n_classes_ctc: int = 62            # 61 TIMIT phonemes + blank=61
    blank_id: int = 61
    alif_ratio_min: float = 0.9
    alif_ratio_max: float = 0.9
    rec_sparsity: float = 0.0          # 0.0 = dense (with zero diagonal)
    dt: float = 1.0
    frame_repeat_ms: float = 5.0
    refractory_ms: float = 2.0
    tau_mem_min: float = 20.0
    tau_mem_max: float = 20.0
    tau_alif_min: float = 500.0
    tau_alif_max: float = 500.0
    tau_r: float = 2.0
    tau_d: float = 5.0
    v_th: float = 0.6
    beta_val: float = 0.07
    i_bias: float = 0.02
    gamma_d: float = 0.3
    input_scale: float = 1.0
    c_reg: float = 10.0
    f_target_hz: float = 20.0
    eprop_mode: str = "symmetric"      # "symmetric" or "random"
    readout_mode: str = "concat"       # "concat", "all", or "last"
    readout_dropout: float = 0.3

    @property
    def frame_repeat_steps(self) -> int:
        return max(1, int(round(self.frame_repeat_ms / self.dt)))

    @property
    def refractory_steps(self) -> int:
        return max(0, int(round(self.refractory_ms / self.dt)))

    @property
    def n_directions(self) -> int:
        return 2 if self.bidirectional else 1

    @property
    def layer_out_dim(self) -> int:
        return self.n_hidden * self.n_directions

    @property
    def f_target_per_step(self) -> float:
        return self.f_target_hz * (self.dt / 1000.0)

    def _logspace(self, lo: float, hi: float) -> List[float]:
        if self.n_layers == 1 or abs(lo - hi) < 1e-12:
            return [float(lo)] * self.n_layers
        return [float(x) for x in np.geomspace(lo, hi, self.n_layers)]

    def _linspace(self, lo: float, hi: float) -> List[float]:
        if self.n_layers == 1:
            return [float(lo)]
        return [float(x) for x in np.linspace(lo, hi, self.n_layers)]

    @property
    def tau_mems(self) -> List[float]:
        return self._logspace(self.tau_mem_min, self.tau_mem_max)

    @property
    def tau_alifs(self) -> List[float]:
        return self._logspace(self.tau_alif_min, self.tau_alif_max)

    @property
    def alif_ratios(self) -> List[float]:
        return self._linspace(self.alif_ratio_min, self.alif_ratio_max)

    @classmethod
    def from_dict(cls, d: Dict) -> "BiLSNNConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class LocalLSNNCell(nn.Module):
    """Single-direction ALIF/LIF recurrent cell supporting exact local e-prop."""

    def __init__(
        self,
        n_in: int,
        n_hidden: int,
        alif_ratio: float,
        tau_mem: float,
        tau_alif: float,
        cfg: BiLSNNConfig,
    ) -> None:
        super().__init__()
        self.n_in = n_in
        self.n_hidden = n_hidden
        self.alpha = math.exp(-cfg.dt / tau_mem)
        self.rho = math.exp(-cfg.dt / tau_alif)
        self.decay_r = math.exp(-cfg.dt / cfg.tau_r)
        self.decay_d = math.exp(-cfg.dt / cfg.tau_d)
        self.syn_scale = 1.0 / (cfg.tau_r * cfg.tau_d)
        self.v_th = cfg.v_th
        self.gamma_d = cfg.gamma_d
        self.i_bias = cfg.i_bias
        self.refractory_steps = cfg.refractory_steps

        n_alif = int(round(n_hidden * alif_ratio))
        beta_vec = torch.zeros(1, n_hidden, dtype=torch.float32)
        if n_alif > 0:
            beta_vec[:, :n_alif] = cfg.beta_val
        self.register_buffer("beta", beta_vec)

        # Recurrent mask: zero diagonal (+ optional sparsity)
        if cfg.rec_sparsity > 0.0:
            mask = (torch.rand(n_hidden, n_hidden) >= cfg.rec_sparsity).float()
        else:
            mask = torch.ones(n_hidden, n_hidden, dtype=torch.float32)
        mask.fill_diagonal_(0.0)
        self.register_buffer("rec_mask", mask)

        # Scale recurrent init by expected fan-in (active connections)
        eff_fan_in = max(1.0, float(mask.sum().item()) / float(n_hidden))
        w_rec_init = (torch.randn(n_hidden, n_hidden) / math.sqrt(eff_fan_in)) * mask
        w_bot_init = torch.randn(n_hidden, n_in) / math.sqrt(n_in)

        self.w_rec = nn.Parameter(w_rec_init)
        self.w_bottom = nn.Parameter(w_bot_init)

    @torch.no_grad()
    def forward_sequence(
        self,
        x_dir: torch.Tensor,         # (T, B, n_in)
        m_dir_t: torch.Tensor,       # (T, B) float32 (1.0=valid, 0.0=pad)
        save_for_eprop: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Runs the cell forward along s = 0..T-1 with strict active-mask gating
        (so leading or trailing padded steps never alter neuron states).
        """
        T, B, _ = x_dir.shape
        d = self.n_hidden
        dev, dt = x_dir.device, x_dir.dtype

        v = torch.zeros((B, d), device=dev, dtype=dt)
        a = torch.zeros((B, d), device=dev, dtype=dt)
        z = torch.zeros((B, d), device=dev, dtype=dt)
        q = torch.zeros((B, d), device=dev, dtype=dt)
        zbb = torch.zeros((B, d), device=dev, dtype=dt)
        ref_count = torch.zeros((B, d), device=dev, dtype=torch.int32)
        spike_count = torch.zeros((B, d), device=dev, dtype=dt)

        w_rec_eff = self.w_rec * self.rec_mask
        w_rec_t = w_rec_eff.t()
        w_bot_t = self.w_bottom.t()
        beta = self.beta

        zbb_hist = torch.empty((T, B, d), device=dev, dtype=dt)
        if save_for_eprop:
            psi_hist = torch.empty((T, B, d), device=dev, dtype=dt)
            b_hist = torch.empty((T, B, d), device=dev, dtype=dt)
            z_hist = torch.empty((T, B, d), device=dev, dtype=dt)
        else:
            psi_hist = b_hist = z_hist = None

        zeros_bd = torch.zeros((B, d), device=dev, dtype=dt)
        zeros_ref = torch.zeros((B, d), device=dev, dtype=torch.int32)

        for s in range(T):
            act = m_dir_t[s].unsqueeze(-1) > 0.5  # (B, 1)
            b = self.v_th + beta * a
            in_ref = ref_count > 0
            fired = (v >= b) & (~in_ref) & act
            z = fired.to(dt)

            zbb = torch.where(act, self.decay_d * zbb + q, zeros_bd)
            q = torch.where(act, self.decay_r * q + self.syn_scale * z, zeros_bd)
            spike_count.add_(z)
            zbb_hist[s] = zbb

            if save_for_eprop:
                diff = torch.abs(v - b) / self.v_th
                psi_raw = (self.gamma_d / self.v_th) * torch.clamp(1.0 - diff, min=0.0)
                psi = torch.where(in_ref | (~act), zeros_bd, psi_raw)
                psi_hist[s] = psi
                b_hist[s] = b
                z_hist[s] = z

            I_in = torch.matmul(x_dir[s], w_bot_t)
            I_rec = torch.matmul(zbb, w_rec_t)
            v_next = self.alpha * v + I_in + I_rec + self.i_bias - z * b
            v = torch.where(act, torch.where(in_ref, v, v_next), zeros_bd)

            ref_dec = torch.clamp(ref_count - 1, min=0)
            ref_next = torch.where(fired, torch.full_like(ref_count, self.refractory_steps), ref_dec)
            ref_count = torch.where(act, ref_next, zeros_ref)
            a = torch.where(act, self.rho * a + z, zeros_bd)

        out: Dict[str, torch.Tensor] = {
            "zbb_hist": zbb_hist,
            "spike_count": spike_count,
        }
        if save_for_eprop:
            assert psi_hist is not None and b_hist is not None and z_hist is not None
            out["psi_hist"] = psi_hist
            out["b_hist"] = b_hist
            out["z_hist"] = z_hist
        return out

    @torch.no_grad()
    def compute_local_eprop_grads(
        self,
        d_h_dir_t: torch.Tensor,     # (T, B, d) in cell's native direction
        x_dir: torch.Tensor,         # (T, B, n_in) in cell's native direction
        m_dir_t: torch.Tensor,       # (T, B) in cell's native direction
        valid_steps: torch.Tensor,   # (B, 1)
        state: Dict[str, torch.Tensor],
        c_reg: float,
        f_target: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact neuron-local vector-adjoint e-prop gradients for w_rec and w_bottom."""
        psi_hist = state["psi_hist"]
        b_hist = state["b_hist"]
        z_hist = state["z_hist"]
        zbb_hist = state["zbb_hist"]
        spike_count = state["spike_count"]

        T, B, d = psi_hist.shape
        dev, dt = psi_hist.device, psi_hist.dtype

        if c_reg > 0.0:
            f_av = spike_count / valid_steps
            L_reg = (c_reg * (f_av - f_target) / valid_steps) / float(B)
        else:
            L_reg = None

        beta = self.beta
        adj_ebb = torch.zeros((B, d), device=dev, dtype=dt)
        adj_qe = torch.zeros((B, d), device=dev, dtype=dt)
        m_v = torch.zeros((B, d), device=dev, dtype=dt)
        m_a = torch.zeros((B, d), device=dev, dtype=dt)
        Mv = torch.zeros((T, B, d), device=dev, dtype=dt)

        for s in range(T - 1, -1, -1):
            act_f = m_dir_t[s].unsqueeze(-1)
            new_adj_ebb = (d_h_dir_t[s] + self.decay_d * adj_ebb) * act_f
            new_adj_qe = (adj_ebb + self.decay_r * adj_qe) * act_f
            L_tilde = self.syn_scale * new_adj_qe
            adj_ebb = new_adj_ebb
            adj_qe = new_adj_qe

            L_tot = (L_tilde + L_reg) * act_f if L_reg is not None else (L_tilde * act_f)
            psi_s = psi_hist[s]
            tot_mv = (L_tot * psi_s + m_v) * act_f
            tot_ma = (-L_tot * psi_s * beta + m_a) * act_f
            Mv[s] = tot_mv

            if s > 0:
                pp = psi_hist[s - 1]
                bp = b_hist[s - 1]
                zp = z_hist[s - 1]
                act_prev = m_dir_t[s - 1].unsqueeze(-1)
                j_vv = self.alpha - bp * pp
                j_va = beta * (pp * bp - zp)
                j_av = pp
                j_aa = self.rho - beta * pp
                m_v = (j_vv * tot_mv + j_av * tot_ma) * act_prev
                m_a = (j_va * tot_mv + j_aa * tot_ma) * act_prev

        if T > 1:
            Mv_shift = Mv[1:].reshape((T - 1) * B, d)
            U_rec = zbb_hist[:-1].reshape((T - 1) * B, d)
            U_bot = x_dir[:-1].reshape((T - 1) * B, self.n_in)
            g_rec = torch.matmul(Mv_shift.t(), U_rec) * self.rec_mask
            g_bot = torch.matmul(Mv_shift.t(), U_bot)
        else:
            g_rec = torch.zeros_like(self.w_rec)
            g_bot = torch.zeros_like(self.w_bottom)

        return g_rec, g_bot


class BiLSNNCTCNetwork(nn.Module):
    """Multi-layer (Bi-)Directional LSNN with local CTC E-prop readouts."""

    def __init__(self, cfg: BiLSNNConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_layers = cfg.n_layers
        self.bidirectional = cfg.bidirectional

        tau_mems = cfg.tau_mems
        tau_alifs = cfg.tau_alifs
        alif_ratios = cfg.alif_ratios

        self.fw_cells = nn.ModuleList()
        self.bw_cells = nn.ModuleList() if cfg.bidirectional else None

        for k in range(cfg.n_layers):
            in_dim = cfg.n_in if k == 0 else cfg.layer_out_dim
            self.fw_cells.append(
                LocalLSNNCell(in_dim, cfg.n_hidden, alif_ratios[k], tau_mems[k], tau_alifs[k], cfg)
            )
            if self.bw_cells is not None:
                self.bw_cells.append(
                    LocalLSNNCell(in_dim, cfg.n_hidden, alif_ratios[k], tau_mems[k], tau_alifs[k], cfg)
                )

        # CTC readout heads
        concat_dim = cfg.layer_out_dim * cfg.n_layers
        self.w_cls = nn.ParameterList()
        self.b_cls = nn.ParameterList()
        self.b_cls_concat = nn.Parameter(torch.zeros(cfg.n_classes_ctc, dtype=torch.float32))
        for k in range(cfg.n_layers):
            fan_in = concat_dim if cfg.readout_mode == "concat" else cfg.layer_out_dim
            self.w_cls.append(
                nn.Parameter(torch.randn(cfg.n_classes_ctc, cfg.layer_out_dim) / math.sqrt(fan_in))
            )
            self.b_cls.append(nn.Parameter(torch.zeros(cfg.n_classes_ctc, dtype=torch.float32)))
            self.register_buffer(
                f"B_cls_{k}",
                torch.randn(cfg.n_classes_ctc, cfg.layer_out_dim) / math.sqrt(cfg.n_classes_ctc),
            )

    def get_broadcast_matrix(self, k: int) -> torch.Tensor:
        if self.cfg.eprop_mode == "symmetric":
            return self.w_cls[k].detach()
        return getattr(self, f"B_cls_{k}")

    def count_params(self) -> Dict[str, int]:
        cell_params = 0
        cell_nonzero = 0
        for cell in self.fw_cells:
            cell_params += cell.w_rec.numel() + cell.w_bottom.numel()
            cell_nonzero += int(cell.rec_mask.sum().item()) + cell.w_bottom.numel()
        if self.bw_cells is not None:
            for cell in self.bw_cells:
                cell_params += cell.w_rec.numel() + cell.w_bottom.numel()
                cell_nonzero += int(cell.rec_mask.sum().item()) + cell.w_bottom.numel()
        readout_params = sum(p.numel() for p in self.w_cls) + self.b_cls_concat.numel()
        return {
            "encoder_dense": cell_params,
            "encoder_nonzero": cell_nonzero,
            "readout": readout_params,
            "total": cell_params + readout_params,
        }

    @torch.no_grad()
    def extract_layer_features(
        self,
        features: torch.Tensor,    # (B, n_frames, n_in)
        mask: torch.Tensor,        # (B, n_frames)
    ) -> Tuple[List[torch.Tensor], List[float]]:
        """
        Inference-only forward pass returning frame-pooled (100 Hz) z_bar_bar per layer:
          each tensor has shape (B, n_frames, layer_out_dim)
        and mean firing rate [Hz] per layer.
        """
        cfg = self.cfg
        R = cfg.frame_repeat_steps
        B, n_frames, _ = features.shape
        x_seq = (features * cfg.input_scale).repeat_interleave(R, dim=1).transpose(0, 1).contiguous()
        m_seq_t = mask.repeat_interleave(R, dim=1).transpose(0, 1).contiguous()
        valid_steps = m_seq_t.sum(dim=0, keepdim=True).t().clamp(min=1.0)  # (B, 1)

        m_bw_t = torch.flip(m_seq_t, dims=[0]) if self.bidirectional else None
        curr_in = x_seq
        layer_feats_100: List[torch.Tensor] = []
        fr_list: List[float] = []

        for k in range(self.n_layers):
            st_fw = self.fw_cells[k].forward_sequence(curr_in, m_seq_t, save_for_eprop=False)
            zbb_fw = st_fw["zbb_hist"]  # (T, B, H)
            fr_fw = float((st_fw["spike_count"] / valid_steps).mean().item() * (1000.0 / cfg.dt))

            if self.bidirectional and self.bw_cells is not None and m_bw_t is not None:
                in_bw = torch.flip(curr_in, dims=[0])
                st_bw = self.bw_cells[k].forward_sequence(in_bw, m_bw_t, save_for_eprop=False)
                zbb_bw = torch.flip(st_bw["zbb_hist"], dims=[0])  # back to original time order
                fr_bw = float((st_bw["spike_count"] / valid_steps).mean().item() * (1000.0 / cfg.dt))
                zbb_layer = torch.cat([zbb_fw, zbb_bw], dim=-1)   # (T, B, 2H)
                fr_list.append(0.5 * (fr_fw + fr_bw))
            else:
                zbb_layer = zbb_fw
                fr_list.append(fr_fw)

            h_100 = (
                zbb_layer.transpose(0, 1)
                .contiguous()
                .view(B, n_frames, R, cfg.layer_out_dim)
                .mean(dim=2)
            )
            layer_feats_100.append(h_100)
            curr_in = zbb_layer

        return layer_feats_100, fr_list


# =============================================================================
# 2. CTC デコード (Greedy / Prefix Beam Search) & 39音素 PER 計算
# =============================================================================
def _logsumexp2(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def levenshtein_distance(ref: Sequence[int], hyp: Sequence[int]) -> int:
    n, m = len(ref), len(hyp)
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
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def ctc_greedy_decode(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor,
    blank_id: int,
) -> List[List[int]]:
    preds = log_probs.argmax(dim=-1).transpose(0, 1).detach().cpu().tolist()
    lengths = input_lengths.detach().cpu().tolist()
    return [
        [k for k, _ in groupby(seq[: int(length)]) if k != blank_id]
        for seq, length in zip(preds, lengths)
    ]


def ctc_prefix_beam_search_single(
    log_probs_np: np.ndarray,
    blank_id: int,
    beam_width: int = 10,
    top_k: Optional[int] = None,
) -> List[int]:
    T, C = log_probs_np.shape
    if T == 0:
        return []
    top_k = min(C, max(beam_width * 2, 10)) if top_k is None else min(C, max(2, top_k))
    beam: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, NEG_INF)}

    for t in range(T):
        lp_t = log_probs_np[t]
        if top_k < C:
            cand_idx = np.argpartition(lp_t, -top_k)[-top_k:]
            cand_list = cand_idx.tolist()
            if blank_id not in cand_idx:
                cand_list.append(blank_id)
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
                    entry = next_beam.get(prefix)
                    if entry is None:
                        next_beam[prefix] = [NEG_INF, p_nb + p_c]
                    else:
                        entry[1] = _logsumexp2(entry[1], p_nb + p_c)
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
    if beam_width <= 1:
        return ctc_greedy_decode(log_probs, input_lengths, blank_id=blank_id)
    lp_batch = log_probs.transpose(0, 1).detach().cpu().numpy()
    lengths = input_lengths.detach().cpu().tolist()
    return [
        ctc_prefix_beam_search_single(lp_seq[: int(length)], blank_id=blank_id, beam_width=beam_width)
        for lp_seq, length in zip(lp_batch, lengths)
    ]


def split_ctc_targets(ctc_targets: torch.Tensor, target_lengths: torch.Tensor) -> List[List[int]]:
    tgt_cpu = ctc_targets.detach().cpu().tolist()
    lens = target_lengths.detach().cpu().tolist()
    out: List[List[int]] = []
    offset = 0
    for tl in lens:
        tl_i = int(tl)
        out.append(tgt_cpu[offset : offset + tl_i])
        offset += tl_i
    return out


def compute_edit_stats_39(
    hyp_61_list: List[List[int]],
    ref_61_list: List[List[int]],
    phn61_to_39: np.ndarray,
) -> Tuple[int, int]:
    edits = 0
    ref_tokens = 0
    for hyp_61, ref_61 in zip(hyp_61_list, ref_61_list):
        hyp_39 = [int(phn61_to_39[p]) for p in hyp_61]
        ref_39 = [int(phn61_to_39[r]) for r in ref_61]
        edits += levenshtein_distance(ref_39, hyp_39)
        ref_tokens += len(ref_39)
    return edits, ref_tokens


# =============================================================================
# 3. 1 バッチ分の学習・評価ステップ
# =============================================================================
def forward_batch_bilsnn_ctc(
    model: BiLSNNCTCNetwork,
    optimizer: Optional[torch.optim.Optimizer],
    features: torch.Tensor,
    mask: torch.Tensor,
    input_lengths: torch.Tensor,
    ctc_targets: torch.Tensor,
    target_lengths: torch.Tensor,
    phn61_to_39: np.ndarray,
    device: torch.device,
    train: bool = True,
    grad_clip: float = 1.0,
    beam_width: int = 1,
) -> Dict[str, object]:
    cfg = model.cfg
    L = model.n_layers
    H = cfg.n_hidden
    R = cfg.frame_repeat_steps
    B, n_frames, _ = features.shape

    feats_dev = features.to(device=device, dtype=torch.float32)
    mask_f = mask.to(device=device, dtype=torch.float32)
    in_lens_dev = input_lengths.to(device=device, dtype=torch.long)
    tgt_lens_dev = target_lengths.to(device=device, dtype=torch.long)
    tgts_dev = ctc_targets.to(device=device, dtype=torch.long)

    x_seq = (feats_dev * cfg.input_scale).repeat_interleave(R, dim=1).transpose(0, 1).contiguous()
    m_seq_t = mask_f.repeat_interleave(R, dim=1).transpose(0, 1).contiguous()  # (T, B)
    m_bw_t = torch.flip(m_seq_t, dims=[0]) if model.bidirectional else None
    valid_steps = m_seq_t.sum(dim=0, keepdim=True).t().clamp(min=1.0)  # (B, 1)

    # 1. 各層の順伝播 (FW および BW)
    curr_in = x_seq
    fw_inputs: List[torch.Tensor] = []
    bw_inputs: List[Optional[torch.Tensor]] = []
    fw_states: List[Dict[str, torch.Tensor]] = []
    bw_states: List[Optional[Dict[str, torch.Tensor]]] = []
    h_list: List[torch.Tensor] = []
    fr_vals: List[float] = []
    loss_reg_val = 0.0
    f_target = cfg.f_target_per_step

    with torch.no_grad():
        for k in range(L):
            fw_inputs.append(curr_in)
            st_fw = model.fw_cells[k].forward_sequence(curr_in, m_seq_t, save_for_eprop=train)
            fw_states.append(st_fw)
            zbb_fw = st_fw["zbb_hist"]
            f_av_fw = st_fw["spike_count"] / valid_steps
            fr_fw = float(f_av_fw.mean().item() * (1000.0 / cfg.dt))
            loss_reg_val += float((0.5 * (f_av_fw - f_target).pow(2).sum(dim=-1)).mean().item())

            if model.bidirectional and model.bw_cells is not None and m_bw_t is not None:
                in_bw = torch.flip(curr_in, dims=[0])
                bw_inputs.append(in_bw)
                st_bw = model.bw_cells[k].forward_sequence(in_bw, m_bw_t, save_for_eprop=train)
                bw_states.append(st_bw)
                zbb_bw = torch.flip(st_bw["zbb_hist"], dims=[0])
                f_av_bw = st_bw["spike_count"] / valid_steps
                fr_bw = float(f_av_bw.mean().item() * (1000.0 / cfg.dt))
                loss_reg_val += float((0.5 * (f_av_bw - f_target).pow(2).sum(dim=-1)).mean().item())

                zbb_layer = torch.cat([zbb_fw, zbb_bw], dim=-1)  # (T, B, 2H)
                fr_vals.append(0.5 * (fr_fw + fr_bw))
            else:
                bw_inputs.append(None)
                bw_states.append(None)
                zbb_layer = zbb_fw
                fr_vals.append(fr_fw)

            h_100 = (
                zbb_layer.transpose(0, 1)
                .contiguous()
                .view(B, n_frames, R, cfg.layer_out_dim)
                .mean(dim=2)
            )
            h_list.append(h_100)
            curr_in = zbb_layer

    # 2. CTC 損失とリードアウト勾配 d_logits の計算
    readout_mode = cfg.readout_mode
    active_layers = list(range(L)) if readout_mode in ("concat", "all") else [L - 1]
    total_ref_tokens_t = tgt_lens_dev.sum().clamp(min=1).float()

    drop_masks: List[Optional[torch.Tensor]] = [None for _ in range(L)]
    h_in_list: List[torch.Tensor] = []
    for k in range(L):
        if train and cfg.readout_dropout > 0.0 and k in active_layers:
            keep_p = 1.0 - cfg.readout_dropout
            dm = (torch.rand_like(h_list[k]) < keep_p).float() / keep_p
            drop_masks[k] = dm
            h_in_list.append(h_list[k] * dm)
        else:
            h_in_list.append(h_list[k])

    d_h_list: List[torch.Tensor] = [torch.zeros_like(h_list[k]) for k in range(L)]
    g_w_cls: Dict[int, torch.Tensor] = {}
    g_b_cls: Dict[int, torch.Tensor] = {}
    g_b_cls_concat: Optional[torch.Tensor] = None
    ctc_loss_tok_dict: Dict[str, float] = {}
    edit_stats_dict: Dict[str, Tuple[int, int]] = {}
    refs_61 = split_ctc_targets(ctc_targets, target_lengths)
    valid_update = True

    if readout_mode == "concat":
        with torch.no_grad():
            logits_val = model.b_cls_concat.view(1, 1, -1).expand(B, n_frames, -1).clone()
            for k in range(L):
                logits_val.add_(torch.matmul(h_in_list[k], model.w_cls[k].t()))

        logits_leaf = logits_val.detach().requires_grad_(train)
        log_probs = F.log_softmax(logits_leaf.transpose(0, 1), dim=-1)
        loss_sum = F.ctc_loss(
            log_probs, tgts_dev, in_lens_dev, tgt_lens_dev,
            blank=cfg.blank_id, reduction="sum", zero_infinity=True,
        )
        loss_utt = loss_sum / float(B)
        ctc_loss_tok_dict["concat"] = float((loss_sum / total_ref_tokens_t).item())

        if train:
            if torch.isfinite(loss_utt) and float(tgt_lens_dev.sum().item()) > 0:
                loss_utt.backward()
                d_logits = logits_leaf.grad.detach() * mask_f.unsqueeze(-1)
                with torch.no_grad():
                    g_b_cls_concat = d_logits.sum(dim=(0, 1))
                    for k in range(L):
                        g_w_cls[k] = torch.einsum("btc,btd->cd", d_logits, h_in_list[k])
                        dh_k = torch.matmul(d_logits, model.get_broadcast_matrix(k))
                        if drop_masks[k] is not None:
                            dh_k = dh_k * drop_masks[k]
                        d_h_list[k] = dh_k
            else:
                valid_update = False

        if not train:
            hyps_61 = ctc_beam_search_decode(log_probs, in_lens_dev, blank_id=cfg.blank_id, beam_width=beam_width)
            edit_stats_dict["concat"] = compute_edit_stats_39(hyps_61, refs_61, phn61_to_39)
    else:
        for k in active_layers:
            with torch.no_grad():
                logits_val = torch.matmul(h_in_list[k], model.w_cls[k].t()) + model.b_cls[k]
            logits_leaf = logits_val.detach().requires_grad_(train)
            log_probs_k = F.log_softmax(logits_leaf.transpose(0, 1), dim=-1)
            loss_sum_k = F.ctc_loss(
                log_probs_k, tgts_dev, in_lens_dev, tgt_lens_dev,
                blank=cfg.blank_id, reduction="sum", zero_infinity=True,
            )
            loss_utt_k = loss_sum_k / float(B)
            ctc_loss_tok_dict[f"l{k + 1}"] = float((loss_sum_k / total_ref_tokens_t).item())

            if train:
                if torch.isfinite(loss_utt_k) and float(tgt_lens_dev.sum().item()) > 0:
                    loss_utt_k.backward()
                    d_logits_k = logits_leaf.grad.detach() * mask_f.unsqueeze(-1)
                    with torch.no_grad():
                        g_b_cls[k] = d_logits_k.sum(dim=(0, 1))
                        g_w_cls[k] = torch.einsum("btc,btd->cd", d_logits_k, h_in_list[k])
                        dh_k = torch.matmul(d_logits_k, model.get_broadcast_matrix(k))
                        if drop_masks[k] is not None:
                            dh_k = dh_k * drop_masks[k]
                        d_h_list[k] = dh_k
                else:
                    valid_update = False

            if not train:
                hyps_61 = ctc_beam_search_decode(log_probs_k, in_lens_dev, blank_id=cfg.blank_id, beam_width=beam_width)
                edit_stats_dict[f"l{k + 1}"] = compute_edit_stats_39(hyps_61, refs_61, phn61_to_39)

    # 3. 厳密な局所 E-prop による FW / BW セル重み更新
    if train and optimizer is not None and valid_update:
        with torch.no_grad():
            optimizer.zero_grad(set_to_none=True)
            trainable_params: List[nn.Parameter] = []

            for k in range(L):
                d_h_step_t = (
                    (d_h_list[k].repeat_interleave(R, dim=1) / float(R))
                    .transpose(0, 1)
                    .contiguous()
                )  # (T, B, layer_out_dim)

                d_h_fw_t = d_h_step_t[:, :, :H]
                g_rec_fw, g_bot_fw = model.fw_cells[k].compute_local_eprop_grads(
                    d_h_dir_t=d_h_fw_t,
                    x_dir=fw_inputs[k],
                    m_dir_t=m_seq_t,
                    valid_steps=valid_steps,
                    state=fw_states[k],
                    c_reg=cfg.c_reg,
                    f_target=f_target,
                )
                model.fw_cells[k].w_rec.grad = g_rec_fw
                model.fw_cells[k].w_bottom.grad = g_bot_fw
                trainable_params.extend([model.fw_cells[k].w_rec, model.fw_cells[k].w_bottom])

                if model.bidirectional and model.bw_cells is not None and m_bw_t is not None:
                    d_h_bw_t = torch.flip(d_h_step_t[:, :, H:], dims=[0])
                    st_bw_k = bw_states[k]
                    in_bw_k = bw_inputs[k]
                    assert st_bw_k is not None and in_bw_k is not None
                    g_rec_bw, g_bot_bw = model.bw_cells[k].compute_local_eprop_grads(
                        d_h_dir_t=d_h_bw_t,
                        x_dir=in_bw_k,
                        m_dir_t=m_bw_t,
                        valid_steps=valid_steps,
                        state=st_bw_k,
                        c_reg=cfg.c_reg,
                        f_target=f_target,
                    )
                    model.bw_cells[k].w_rec.grad = g_rec_bw
                    model.bw_cells[k].w_bottom.grad = g_bot_bw
                    trainable_params.extend([model.bw_cells[k].w_rec, model.bw_cells[k].w_bottom])

                if k in g_w_cls:
                    model.w_cls[k].grad = g_w_cls[k]
                    trainable_params.append(model.w_cls[k])
                if readout_mode != "concat" and k in g_b_cls:
                    model.b_cls[k].grad = g_b_cls[k]
                    trainable_params.append(model.b_cls[k])

            if readout_mode == "concat" and g_b_cls_concat is not None:
                model.b_cls_concat.grad = g_b_cls_concat
                trainable_params.append(model.b_cls_concat)

            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            optimizer.step()

            for k in range(L):
                model.fw_cells[k].w_rec.mul_(model.fw_cells[k].rec_mask)
                if model.bw_cells is not None:
                    model.bw_cells[k].w_rec.mul_(model.bw_cells[k].rec_mask)

    return {
        "loss_reg": loss_reg_val,
        "fr_hz": fr_vals,
        "ctc_loss_tok": ctc_loss_tok_dict,
        "edit_stats": edit_stats_dict,
        "n_ref_tokens": float(tgt_lens_dev.sum().item()),
    }


def run_epoch(
    model: BiLSNNCTCNetwork,
    loader: DataLoader,
    optimizer: Optional[torch.optim.Optimizer],
    phn61_to_39: np.ndarray,
    device: torch.device,
    grad_clip: float = 1.0,
    beam_width: int = 1,
    log_every: int = 50,
) -> Dict[str, object]:
    is_train = optimizer is not None
    L = model.n_layers
    readout_mode = model.cfg.readout_mode

    fr_sums = [0.0 for _ in range(L)]
    reg_sum = 0.0
    ctc_weighted_sum: Dict[str, float] = {}
    edits_sum: Dict[str, int] = {}
    refs_sum: Dict[str, int] = {}
    total_tok = 0.0
    n_batches = 0
    t0 = time.time()

    for b_idx, batch in enumerate(loader, start=1):
        res = forward_batch_bilsnn_ctc(
            model=model,
            optimizer=optimizer,
            features=batch["features"],
            mask=batch["mask"],
            input_lengths=batch["input_lengths"],
            ctc_targets=batch["ctc_targets"],
            target_lengths=batch["target_lengths"],
            phn61_to_39=phn61_to_39,
            device=device,
            train=is_train,
            grad_clip=grad_clip,
            beam_width=beam_width,
        )
        nt = float(res["n_ref_tokens"])
        total_tok += nt
        reg_sum += float(res["loss_reg"])
        n_batches += 1

        fr_list: List[float] = res["fr_hz"]  # type: ignore
        for k in range(L):
            fr_sums[k] += fr_list[k]

        ctc_dict: Dict[str, float] = res["ctc_loss_tok"]  # type: ignore
        for key, val in ctc_dict.items():
            ctc_weighted_sum[key] = ctc_weighted_sum.get(key, 0.0) + val * nt

        ed_dict: Dict[str, Tuple[int, int]] = res["edit_stats"]  # type: ignore
        for key, (ed, rf) in ed_dict.items():
            edits_sum[key] = edits_sum.get(key, 0) + ed
            refs_sum[key] = refs_sum.get(key, 0) + rf

        if is_train and (b_idx % log_every == 0 or b_idx == len(loader)):
            elapsed = time.time() - t0
            loss_str = ", ".join(f"{k}:{v:.3f}" for k, v in ctc_dict.items())
            fr_str = ", ".join(f"L{k+1}:{fr_list[k]:.1f}" for k in range(L))
            print(
                f"    [{b_idx:04d}/{len(loader):04d}] ({elapsed/b_idx:.2f}s/b) "
                f"| CTC({loss_str}) | FR[Hz]({fr_str})"
            )

    primary_key = "concat" if readout_mode == "concat" else f"l{L}"
    ctc_avg = {k: v / max(1.0, total_tok) for k, v in ctc_weighted_sum.items()}
    per_avg = {k: (100.0 * edits_sum[k] / max(1, refs_sum[k])) for k in edits_sum.keys()}

    return {
        "loss_reg": reg_sum / max(1, n_batches),
        "fr_hz": {f"l{k+1}": fr_sums[k] / max(1, n_batches) for k in range(L)},
        "ctc_loss": ctc_avg,
        "per_39": per_avg,
        "primary_key": primary_key,
        "primary_loss": ctc_avg.get(primary_key, float("nan")),
        "primary_per": per_avg.get(primary_key, float("nan")),
        "elapsed_sec": time.time() - t0,
    }


def compute_scheduled_lr(base_lr: float, epoch: int, lr_decay_every: int, lr_decay: float) -> float:
    if lr_decay_every <= 0:
        return base_lr
    return base_lr * (lr_decay ** ((epoch - 1) // lr_decay_every))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train (Bi-)Directional Supervised CTC E-prop LSNN on TIMIT.")
    parser.add_argument("--timit_dir", type=str, required=True, help="Preprocessed TIMIT directory (timit_v1)")
    parser.add_argument("--hpeprop_dir", type=str, required=True, help="Path to Code/HP_E-prop (for src_cpc/dataset.py)")
    parser.add_argument("--save_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--resume", type=str, default="", help="Optional checkpoint (.pt) to resume from")
    parser.add_argument("--feature_type", type=str, default="fbank", choices=["fbank", "mfcc"])
    parser.add_argument("--n_layers", type=int, default=3)
    parser.add_argument("--n_hidden", type=int, default=400, help="Neurons per direction (400 bidir -> 800/layer, 2400 total)")
    parser.add_argument("--bidirectional", action="store_true", default=True, help="Use bidirectional LSNN (default: True)")
    parser.add_argument("--unidirectional", dest="bidirectional", action="store_false", help="Use strictly causal unidirectional LSNN")
    parser.add_argument("--tau_mem_min", type=float, default=20.0)
    parser.add_argument("--tau_mem_max", type=float, default=20.0)
    parser.add_argument("--tau_alif_min", type=float, default=500.0)
    parser.add_argument("--tau_alif_max", type=float, default=500.0)
    parser.add_argument("--alif_ratio_min", type=float, default=0.9)
    parser.add_argument("--alif_ratio_max", type=float, default=0.9)
    parser.add_argument("--rec_sparsity", type=float, default=0.0, help="0.0=dense (paper default), 0.9=90% sparse")
    parser.add_argument("--frame_repeat_ms", type=float, default=5.0)
    parser.add_argument("--refractory_ms", type=float, default=2.0)
    parser.add_argument("--c_reg", type=float, default=10.0)
    parser.add_argument("--f_target_hz", type=float, default=20.0)
    parser.add_argument("--eprop_mode", type=str, default="symmetric", choices=["symmetric", "random"])
    parser.add_argument("--readout_mode", type=str, default="concat", choices=["concat", "all", "last"])
    parser.add_argument("--readout_dropout", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr_decay_every", type=int, default=15)
    parser.add_argument("--lr_decay", type=float, default=0.5)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--beam_width", type=int, default=10)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    src_cpc = os.path.join(os.path.abspath(args.hpeprop_dir), "src_cpc")
    if src_cpc not in sys.path:
        sys.path.insert(0, src_cpc)
    from dataset import TimitDataset, load_phoneme_mappings, timit_collate_fn  # type: ignore

    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    phn_meta = load_phoneme_mappings(args.timit_dir)
    n_classes_61 = int(phn_meta["num_classes_61"])  # 61
    blank_id = int(phn_meta["blank_id_61"])         # 61
    n_classes_ctc = n_classes_61 + 1                # 62
    phn61_to_39 = np.asarray(phn_meta["phn61_to_39"], dtype=np.int64)

    train_set = TimitDataset(args.timit_dir, split="train", feature_type=args.feature_type, use_reduced_ctc_targets=False)
    dev_set = TimitDataset(args.timit_dir, split="develop", feature_type=args.feature_type, use_reduced_ctc_targets=False)
    test_set = TimitDataset(args.timit_dir, split="test", feature_type=args.feature_type, use_reduced_ctc_targets=False)

    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        collate_fn=timit_collate_fn, num_workers=2, pin_memory=(device.type == "cuda"), generator=gen,
    )
    dev_loader = DataLoader(
        dev_set, batch_size=args.batch_size, shuffle=False,
        collate_fn=timit_collate_fn, num_workers=2, pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_set, batch_size=args.batch_size, shuffle=False,
        collate_fn=timit_collate_fn, num_workers=2, pin_memory=(device.type == "cuda"),
    )

    resume_ckpt = None
    if args.resume:
        if not os.path.isfile(args.resume):
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = BiLSNNConfig.from_dict(resume_ckpt["config"])
    else:
        cfg = BiLSNNConfig(
            n_in=train_set.feature_dim,
            n_layers=args.n_layers,
            n_hidden=args.n_hidden,
            bidirectional=args.bidirectional,
            n_classes_ctc=n_classes_ctc,
            blank_id=blank_id,
            alif_ratio_min=args.alif_ratio_min,
            alif_ratio_max=args.alif_ratio_max,
            rec_sparsity=args.rec_sparsity,
            frame_repeat_ms=args.frame_repeat_ms,
            refractory_ms=args.refractory_ms,
            tau_mem_min=args.tau_mem_min,
            tau_mem_max=args.tau_mem_max,
            tau_alif_min=args.tau_alif_min,
            tau_alif_max=args.tau_alif_max,
            c_reg=args.c_reg,
            f_target_hz=args.f_target_hz,
            eprop_mode=args.eprop_mode,
            readout_mode=args.readout_mode,
            readout_dropout=args.readout_dropout,
        )

    model = BiLSNNCTCNetwork(cfg).to(device)
    p_info = model.count_params()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, eps=1e-5, weight_decay=args.weight_decay
    )

    start_epoch = 1
    best_dev_per = float("inf")
    history: List[Dict] = []

    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state_dict"])
        if "optimizer_state_dict" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        best_dev_per = float(resume_ckpt.get("best_dev_per", float("inf")))
        hist_path = os.path.join(args.save_dir, "history.json")
        if os.path.isfile(hist_path):
            with open(hist_path, "r", encoding="utf-8") as f:
                history = json.load(f)
            history = [h for h in history if int(h.get("epoch", 0)) < start_epoch]
        print(
            f"[Resumed] Loaded {args.resume} (epoch={start_epoch - 1}, best_dev_per={best_dev_per:.2f}%). "
            f"Continuing Epoch {start_epoch:02d} -> {args.epochs:02d}."
        )
    else:
        dir_str = "Bidirectional" if cfg.bidirectional else "Unidirectional"
        total_neurons = cfg.layer_out_dim * cfg.n_layers
        print(
            f"Initialized {dir_str} CTC E-prop LSNN on {device} | "
            f"layers={cfg.n_layers}, hidden/dir={cfg.n_hidden} ({cfg.layer_out_dim}/layer, {total_neurons} total) | "
            f"encoder_nonzero={p_info['encoder_nonzero']:,} ({p_info['encoder_nonzero']/1e6:.2f}M) | "
            f"eprop={cfg.eprop_mode}, readout={cfg.readout_mode}, drop={cfg.readout_dropout} | "
            f"tau_mem={cfg.tau_mems}, tau_alif={cfg.tau_alifs}, alif={cfg.alif_ratios}, ref={cfg.refractory_ms}ms"
        )

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "task": "supervised_ctc_phoneme_eprop",
        "timit_dir": os.path.abspath(args.timit_dir),
        "params": p_info,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "lr_decay_every": args.lr_decay_every,
        "lr_decay": args.lr_decay,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "seed": args.seed,
        "config": asdict(cfg),
    }
    with open(os.path.join(args.save_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    for ep in range(start_epoch, args.epochs + 1):
        lr_now = compute_scheduled_lr(args.lr, ep, args.lr_decay_every, args.lr_decay)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        print(f"\n--- Epoch {ep:02d}/{args.epochs:02d} (lr={lr_now:.2e}) ---")
        tr = run_epoch(model, train_loader, optimizer, phn61_to_39, device, grad_clip=args.grad_clip, beam_width=1)
        dv = run_epoch(model, dev_loader, None, phn61_to_39, device, grad_clip=args.grad_clip, beam_width=1)

        dev_per_primary = float(dv["primary_per"])
        is_best = dev_per_primary < best_dev_per
        if is_best:
            best_dev_per = dev_per_primary

        ckpt_payload = {
            "epoch": ep,
            "config": asdict(cfg),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "dev_per_primary": dev_per_primary,
            "best_dev_per": best_dev_per,
            "dev_metrics": dv,
            "params": p_info,
        }
        torch.save(ckpt_payload, os.path.join(args.save_dir, "last_model.pt"))
        if is_best:
            torch.save(ckpt_payload, os.path.join(args.save_dir, "best_model.pt"))
        if args.save_every > 0 and ep % args.save_every == 0:
            torch.save(ckpt_payload, os.path.join(args.save_dir, f"epoch_{ep:02d}.pt"))

        rec = {"epoch": ep, "lr": lr_now, "train": tr, "dev": dv, "is_best": is_best}
        history.append(rec)
        with open(os.path.join(args.save_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

        tr_loss_str = ", ".join(f"{k}:{v:.3f}" for k, v in tr["ctc_loss"].items())  # type: ignore
        dv_loss_str = ", ".join(f"{k}:{v:.3f}" for k, v in dv["ctc_loss"].items())  # type: ignore
        dv_per_str = ", ".join(f"{k}:{v:.2f}%" for k, v in dv["per_39"].items())     # type: ignore
        fr_str = ", ".join(f"{k.upper()}:{v:.1f}" for k, v in tr["fr_hz"].items())   # type: ignore
        tot_min = (float(tr["elapsed_sec"]) + float(dv["elapsed_sec"])) / 60.0
        print(
            f"Epoch {ep:02d}/{args.epochs:02d} ({tot_min:.2f} min) | "
            f"Train CTC({tr_loss_str}), FR({fr_str}) | "
            f"Dev CTC({dv_loss_str}), PER39({dv_per_str}) {'[BEST]' if is_best else ''}"
        )

    # Best checkpoint で Greedy / Prefix Beam Search 最終評価
    best_ckpt = torch.load(os.path.join(args.save_dir, "best_model.pt"), map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    dv_greedy = run_epoch(model, dev_loader, None, phn61_to_39, device, beam_width=1)
    te_greedy = run_epoch(model, test_loader, None, phn61_to_39, device, beam_width=1)
    dv_beam = run_epoch(model, dev_loader, None, phn61_to_39, device, beam_width=args.beam_width)
    te_beam = run_epoch(model, test_loader, None, phn61_to_39, device, beam_width=args.beam_width)

    print(f"\n=== Final CTC Evaluation (Best Epoch={best_ckpt['epoch']} | bidir={cfg.bidirectional}) ===")
    print(f"  [Greedy] Develop PER(39)  : {dv_greedy['per_39']} (CTC: {dv_greedy['ctc_loss']})")
    print(f"  [Greedy] Core Test PER(39): {te_greedy['per_39']} (CTC: {te_greedy['ctc_loss']})")
    print(f"  [Beam{args.beam_width:02d}] Develop PER(39)  : {dv_beam['per_39']}")
    print(f"  [Beam{args.beam_width:02d}] Core Test PER(39): {te_beam['per_39']}")

    with open(os.path.join(args.save_dir, "test_eval.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_epoch": best_ckpt["epoch"],
                "beam_width": args.beam_width,
                "dev_greedy": dv_greedy,
                "test_greedy": te_greedy,
                "dev_beam": dv_beam,
                "test_beam": te_beam,
            },
            f, indent=2, ensure_ascii=False,
        )
    print(f"[Done] Saved to: {os.path.abspath(args.save_dir)}")


if __name__ == "__main__":
    main()
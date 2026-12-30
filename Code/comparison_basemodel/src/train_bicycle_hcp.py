#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BiCycle-HCP E-prop:
  Hierarchical Contrastive Predictive E-prop with:
    1) Strictly causal (unidirectional in time) Bottom-up <-> Top-down Feedback Cycle
       (each layer k receives bottom-up input + recurrent + top-down feedback from layer k+1)
    2) Alternating Single-End Clamping (Audio-clamped Phase A <-> Phoneme-clamped Phase B)
       to align acoustic and phonetic feature spaces across all cortical layers.
    3) Strictly local E-prop learning (NO BPTT, NO inter-layer backprop) via exact
       neuron-local vector-adjoint summation for w_rec, w_bottom, and w_fb.

Ablation flags:
  - `--fb_gain 0.0`       : disables top-down feedback (reduces to bottom-up only)
  - `--no_phoneme_clamp`  : disables Phase B (audio-only feedback cycle)
  - `--lambda_cls 0.0`    : disables top-layer phoneme CE readout in Phase A

Usage:
    python3 Code/comparison_basemodel/src/train_bicycle_hcp.py \
        --timit_dir Code/HP_E-prop/data/processed/timit_v1 \
        --hpeprop_dir Code/HP_E-prop \
        --save_dir Code/comparison_basemodel/runs/bicycle_hcp_3L512_timit_20ep \
        --n_layers 3 --n_hidden 512 --fb_gain 0.3 --phn_in_gain 1.5 \
        --epochs 20 --batch_size 16 --lr 0.001 --device cuda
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
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# 1. Config & BiCycle-HCP Network
# =============================================================================
@dataclass
class BiCycleHCPConfig:
    n_in: int = 123
    n_phonemes: int = 61
    n_layers: int = 3
    n_hidden: int = 512
    alif_ratio_min: float = 0.5
    alif_ratio_max: float = 0.8
    rec_sparsity: float = 0.9
    fb_sparsity: float = 0.9
    fb_gain: float = 0.3              # Top-down feedback gain between cortical layers
    phn_in_gain: float = 1.5          # Top-port phoneme clamp gain into top layer
    dt: float = 1.0
    frame_repeat_ms: float = 5.0
    refractory_ms: float = 5.0
    tau_mem_min: float = 10.0
    tau_mem_max: float = 40.0
    tau_alif_min: float = 100.0
    tau_alif_max: float = 300.0
    tau_r: float = 2.0
    tau_d: float = 5.0
    v_th: float = 0.6
    beta_val: float = 0.07
    i_bias: float = 0.02
    gamma_d: float = 0.3
    input_scale: float = 1.0
    c_reg: float = 10.0
    f_target_hz: float = 30.0
    cpc_temperature: float = 0.1
    cpc_neg_intra: int = 16
    cpc_neg_cross: int = 16
    cpc_neg_guard: int = 4
    lambda_cpc: float = 1.0
    lambda_cls: float = 0.5           # Top-layer phoneme prediction in Phase A
    lambda_align: float = 1.0         # Cross-modal audio<->phoneme alignment in Phase B
    lambda_td_aud: float = 0.5        # L1 top-down acoustic prediction in Phase B
    use_phoneme_clamp: bool = True

    @property
    def frame_repeat_steps(self) -> int:
        return max(1, int(round(self.frame_repeat_ms / self.dt)))

    @property
    def refractory_steps(self) -> int:
        return max(0, int(round(self.refractory_ms / self.dt)))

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

    @property
    def cpc_horizons(self) -> Tuple[Tuple[int, ...], ...]:
        if self.n_layers == 3:
            return ((4, 6, 8), (6, 9, 12), (8, 12, 16))
        # General fallback for arbitrary layer counts
        out = []
        for k in range(self.n_layers):
            base = 4 + 2 * k
            out.append((base, int(round(base * 1.5)), base * 2))
        return tuple(out)

    @classmethod
    def from_dict(cls, d: Dict) -> "BiCycleHCPConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class BiCycleCorticalLayer(nn.Module):
    """
    Single cortical layer with:
      - Bottom-up weights w_bottom (n_hidden, n_bot)
      - Sparse recurrent weights w_rec (n_hidden, n_hidden)
      - Top-down feedback weights w_fb (n_hidden, n_fb)
    """

    def __init__(
        self,
        n_bot: int,
        n_hidden: int,
        n_fb: int,
        alif_ratio: float,
        tau_mem: float,
        tau_alif: float,
        is_top_layer: bool,
        cfg: BiCycleHCPConfig,
    ) -> None:
        super().__init__()
        self.n_bot = n_bot
        self.n_hidden = n_hidden
        self.n_fb = n_fb
        self.is_top_layer = is_top_layer

        self.alpha = math.exp(-cfg.dt / tau_mem)
        self.rho = math.exp(-cfg.dt / tau_alif)
        self.decay_r = math.exp(-cfg.dt / cfg.tau_r)
        self.decay_d = math.exp(-cfg.dt / cfg.tau_d)
        self.syn_scale = 1.0 / (cfg.tau_r * cfg.tau_d)
        self.v_th = cfg.v_th
        self.gamma_d = cfg.gamma_d
        self.i_bias = cfg.i_bias
        self.refractory_steps = cfg.refractory_steps
        self.fb_gain = cfg.phn_in_gain if is_top_layer else cfg.fb_gain

        n_alif = int(round(n_hidden * alif_ratio))
        beta_vec = torch.zeros(1, n_hidden, dtype=torch.float32)
        if n_alif > 0:
            beta_vec[:, :n_alif] = cfg.beta_val
        self.register_buffer("beta", beta_vec)

        # Sparse recurrent mask (zero diagonal)
        if cfg.rec_sparsity > 0.0:
            rec_mask = (torch.rand(n_hidden, n_hidden) >= cfg.rec_sparsity).float()
        else:
            rec_mask = torch.ones(n_hidden, n_hidden, dtype=torch.float32)
        rec_mask.fill_diagonal_(0.0)
        self.register_buffer("rec_mask", rec_mask)

        # Sparse top-down feedback mask (dense for top-layer phoneme input)
        if (not is_top_layer) and cfg.fb_sparsity > 0.0:
            fb_mask = (torch.rand(n_hidden, n_fb) >= cfg.fb_sparsity).float()
        else:
            fb_mask = torch.ones(n_hidden, n_fb, dtype=torch.float32)
        self.register_buffer("fb_mask", fb_mask)

        eff_rec_fan = max(1.0, float(rec_mask.sum().item()) / float(n_hidden))
        eff_fb_fan = max(1.0, float(fb_mask.sum().item()) / float(n_hidden))

        self.w_rec = nn.Parameter((torch.randn(n_hidden, n_hidden) / math.sqrt(eff_rec_fan)) * rec_mask)
        self.w_bottom = nn.Parameter(torch.randn(n_hidden, n_bot) / math.sqrt(n_bot))
        self.w_fb = nn.Parameter((torch.randn(n_hidden, n_fb) / math.sqrt(eff_fb_fan)) * fb_mask)

    @torch.no_grad()
    def compute_local_eprop_grads(
        self,
        d_h_frame: torch.Tensor,      # (B, n_frames, H)
        u_bot_hist: torch.Tensor,     # (T, B, n_bot)
        u_fb_hist: Optional[torch.Tensor],  # (T, B, n_fb) or None
        m_seq_t: torch.Tensor,        # (T, B)
        valid_steps: torch.Tensor,    # (B, 1)
        psi_hist: torch.Tensor,       # (T, B, H)
        b_hist: torch.Tensor,         # (T, B, H)
        z_hist: torch.Tensor,         # (T, B, H)
        zbb_hist: torch.Tensor,       # (T, B, H)
        spike_count: torch.Tensor,    # (B, H)
        repeat_steps: int,
        c_reg: float,
        f_target: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Exact neuron-local vector-adjoint e-prop gradients for w_rec, w_bottom, w_fb."""
        T, B, d = psi_hist.shape
        dev, dt = psi_hist.device, psi_hist.dtype

        L_sig_t = (d_h_frame.repeat_interleave(repeat_steps, dim=1) / float(repeat_steps))
        L_sig_t = L_sig_t.transpose(0, 1) * m_seq_t.unsqueeze(-1)  # (T, B, d)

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
            act_f = m_seq_t[s].unsqueeze(-1)
            new_adj_ebb = (L_sig_t[s] + self.decay_d * adj_ebb) * act_f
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
                act_prev = m_seq_t[s - 1].unsqueeze(-1)
                j_vv = self.alpha - bp * pp
                j_va = beta * (pp * bp - zp)
                j_av = pp
                j_aa = self.rho - beta * pp
                m_v = (j_vv * tot_mv + j_av * tot_ma) * act_prev
                m_a = (j_va * tot_mv + j_aa * tot_ma) * act_prev

        if T > 1:
            Mv_shift = Mv[1:].reshape((T - 1) * B, d)
            g_rec = torch.matmul(Mv_shift.t(), zbb_hist[:-1].reshape((T - 1) * B, d)) * self.rec_mask
            g_bot = torch.matmul(Mv_shift.t(), u_bot_hist[:-1].reshape((T - 1) * B, self.n_bot))
            if u_fb_hist is not None and self.fb_gain > 0.0:
                g_fb = (
                    self.fb_gain
                    * torch.matmul(Mv_shift.t(), u_fb_hist[:-1].reshape((T - 1) * B, self.n_fb))
                    * self.fb_mask
                )
            else:
                g_fb = None
        else:
            g_rec = torch.zeros_like(self.w_rec)
            g_bot = torch.zeros_like(self.w_bottom)
            g_fb = torch.zeros_like(self.w_fb) if u_fb_hist is not None else None

        return g_rec, g_bot, g_fb


class BiCycleHCPNetwork(nn.Module):
    """
    Strictly causal multi-layer SNN with closed-loop bottom-up / top-down
    predictive feedback cycles and dual-end (audio / phoneme) clamping ports.
    """

    def __init__(self, cfg: BiCycleHCPConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_layers = cfg.n_layers
        tau_mems = cfg.tau_mems
        tau_alifs = cfg.tau_alifs
        alif_ratios = cfg.alif_ratios

        self.layers = nn.ModuleList()
        for k in range(cfg.n_layers):
            n_bot = cfg.n_in if k == 0 else cfg.n_hidden
            is_top = (k == cfg.n_layers - 1)
            n_fb = cfg.n_phonemes if is_top else cfg.n_hidden
            self.layers.append(
                BiCycleCorticalLayer(
                    n_bot=n_bot,
                    n_hidden=cfg.n_hidden,
                    n_fb=n_fb,
                    alif_ratio=alif_ratios[k],
                    tau_mem=tau_mems[k],
                    tau_alif=tau_alifs[k],
                    is_top_layer=is_top,
                    cfg=cfg,
                )
            )

        # Phase A: Hierarchical causal CPC heads (layer k predicts lower layer / audio)
        self.cpc_heads = nn.ModuleList()
        for k, horizons_k in enumerate(cfg.cpc_horizons):
            tgt_dim = cfg.n_in if k == 0 else cfg.n_hidden
            self.cpc_heads.append(
                nn.ModuleList([nn.Linear(cfg.n_hidden, tgt_dim, bias=False) for _ in horizons_k])
            )

        # Phase A: Top-layer phoneme prediction head
        self.phn_cls_head = nn.Linear(cfg.n_hidden, cfg.n_phonemes)

        # Phase B: Cross-modal alignment heads (project phoneme-clamped h_k -> audio-clamped h_k space)
        self.align_heads = nn.ModuleList([
            nn.Linear(cfg.n_hidden, cfg.n_hidden, bias=False) for _ in range(cfg.n_layers)
        ])

        # Phase B: Top-down acoustic prediction head from L1 -> fbank
        self.td_aud_head = nn.Linear(cfg.n_hidden, cfg.n_in, bias=False)

    def count_params(self) -> Dict[str, int]:
        enc_nz = 0
        for layer in self.layers:
            enc_nz += int(layer.rec_mask.sum().item())
            enc_nz += layer.w_bottom.numel()
            if layer.fb_gain > 0.0:
                enc_nz += int(layer.fb_mask.sum().item())
        return {"encoder_nonzero": enc_nz}

    @torch.no_grad()
    def forward_dynamics(
        self,
        audio_features: Optional[torch.Tensor],   # (B, n_frames, n_in) or None
        phoneme_onehot: Optional[torch.Tensor],   # (B, n_frames, n_phonemes) or None
        mask_f: torch.Tensor,                     # (B, n_frames)
        save_for_eprop: bool = False,
    ) -> Dict[str, object]:
        """
        Runs the closed-loop bottom-up + top-down feedback SNN dynamics strictly
        causally over 1 ms steps.
          - Audio-clamped (Phase A / Inference): audio_features != None, phoneme_onehot = None
          - Phoneme-clamped (Phase B):           audio_features = None,  phoneme_onehot != None
        """
        cfg = self.cfg
        L = self.n_layers
        H = cfg.n_hidden
        R = cfg.frame_repeat_steps
        B, n_frames = mask_f.shape
        T = n_frames * R
        dev, dt = mask_f.device, mask_f.dtype

        m_seq_t = mask_f.repeat_interleave(R, dim=1).transpose(0, 1).contiguous()  # (T, B)
        valid_steps = m_seq_t.sum(dim=0, keepdim=True).t().clamp(min=1.0)         # (B, 1)

        if audio_features is not None:
            x_aud_t = (audio_features * cfg.input_scale).repeat_interleave(R, dim=1).transpose(0, 1).contiguous()
        else:
            x_aud_t = None

        if phoneme_onehot is not None:
            x_phn_t = phoneme_onehot.repeat_interleave(R, dim=1).transpose(0, 1).contiguous()
        else:
            x_phn_t = None

        # Precompute effective weights
        w_rec_t = [(layer.w_rec * layer.rec_mask).t() for layer in self.layers]
        w_bot_t = [layer.w_bottom.t() for layer in self.layers]
        w_fb_t = [(layer.w_fb * layer.fb_mask).t() for layer in self.layers]

        v = [torch.zeros((B, H), device=dev, dtype=dt) for _ in range(L)]
        a = [torch.zeros((B, H), device=dev, dtype=dt) for _ in range(L)]
        q = [torch.zeros((B, H), device=dev, dtype=dt) for _ in range(L)]
        zbb = [torch.zeros((B, H), device=dev, dtype=dt) for _ in range(L)]
        ref_c = [torch.zeros((B, H), device=dev, dtype=torch.int32) for _ in range(L)]
        spike_counts = [torch.zeros((B, H), device=dev, dtype=dt) for _ in range(L)]

        zeros_bh = torch.zeros((B, H), device=dev, dtype=dt)
        zeros_ref = torch.zeros((B, H), device=dev, dtype=torch.int32)

        if save_for_eprop:
            psi_hist = [torch.empty((T, B, H), device=dev, dtype=dt) for _ in range(L)]
            b_hist = [torch.empty((T, B, H), device=dev, dtype=dt) for _ in range(L)]
            z_hist = [torch.empty((T, B, H), device=dev, dtype=dt) for _ in range(L)]
            zbb_hist = [torch.empty((T, B, H), device=dev, dtype=dt) for _ in range(L)]
        else:
            psi_hist = b_hist = z_hist = zbb_hist = []
            zbb_frame_sum = [torch.zeros((B, n_frames, H), device=dev, dtype=dt) for _ in range(L)]

        for s in range(T):
            act = m_seq_t[s].unsqueeze(-1) > 0.5
            f_idx = s // R

            # Step 1: Spike & synaptic filter update across all layers simultaneously
            z_curr: List[torch.Tensor] = []
            b_curr: List[torch.Tensor] = []
            zbb_curr: List[torch.Tensor] = []
            for k in range(L):
                layer = self.layers[k]
                b_k = layer.v_th + layer.beta * a[k]
                in_ref = ref_c[k] > 0
                fired = (v[k] >= b_k) & (~in_ref) & act
                z_k = fired.to(dt)

                zbb[k] = torch.where(act, layer.decay_d * zbb[k] + q[k], zeros_bh)
                q[k] = torch.where(act, layer.decay_r * q[k] + layer.syn_scale * z_k, zeros_bh)
                spike_counts[k].add_(z_k)

                z_curr.append(z_k)
                b_curr.append(b_k)
                zbb_curr.append(zbb[k])

                if save_for_eprop:
                    diff = torch.abs(v[k] - b_k) / layer.v_th
                    psi_raw = (layer.gamma_d / layer.v_th) * torch.clamp(1.0 - diff, min=0.0)
                    psi_k = torch.where(in_ref | (~act), zeros_bh, psi_raw)
                    psi_hist[k][s] = psi_k
                    b_hist[k][s] = b_k
                    z_hist[k][s] = z_k
                    zbb_hist[k][s] = zbb[k]
                else:
                    zbb_frame_sum[k][:, f_idx, :].add_(zbb[k])

            # Step 2: Membrane & adaptation update (Bottom-up + Recurrent + Top-down Feedback Cycle)
            for k in range(L):
                layer = self.layers[k]
                I_rec = torch.matmul(zbb_curr[k], w_rec_t[k])

                # Bottom-up drive
                if k == 0:
                    if x_aud_t is not None:
                        I_bot = torch.matmul(x_aud_t[s], w_bot_t[0])
                    else:
                        I_bot = zeros_bh
                else:
                    I_bot = torch.matmul(zbb_curr[k - 1], w_bot_t[k])

                # Top-down feedback drive
                if k < L - 1:
                    if layer.fb_gain > 0.0:
                        I_fb = layer.fb_gain * torch.matmul(zbb_curr[k + 1], w_fb_t[k])
                    else:
                        I_fb = zeros_bh
                else:
                    if x_phn_t is not None and layer.fb_gain > 0.0:
                        I_fb = layer.fb_gain * torch.matmul(x_phn_t[s], w_fb_t[k])
                    else:
                        I_fb = zeros_bh

                in_ref = ref_c[k] > 0
                fired_b = z_curr[k] > 0.5
                v_next = layer.alpha * v[k] + I_bot + I_rec + I_fb + layer.i_bias - z_curr[k] * b_curr[k]
                v[k] = torch.where(act, torch.where(in_ref, v[k], v_next), zeros_bh)

                ref_dec = torch.clamp(ref_c[k] - 1, min=0)
                ref_next = torch.where(fired_b, torch.full_like(ref_c[k], layer.refractory_steps), ref_dec)
                ref_c[k] = torch.where(act, ref_next, zeros_ref)
                a[k] = torch.where(act, layer.rho * a[k] + z_curr[k], zeros_bh)

        if save_for_eprop:
            h_100 = [
                zbb_hist[k].transpose(0, 1).contiguous().view(B, n_frames, R, H).mean(dim=2)
                for k in range(L)
            ]
        else:
            h_100 = [zbb_frame_sum[k] / float(R) for k in range(L)]

        fr_hz = [
            float((spike_counts[k] / valid_steps).mean().item() * (1000.0 / cfg.dt))
            for k in range(L)
        ]

        return {
            "h_100": h_100,
            "fr_hz": fr_hz,
            "m_seq_t": m_seq_t,
            "valid_steps": valid_steps,
            "spike_counts": spike_counts,
            "psi_hist": psi_hist,
            "b_hist": b_hist,
            "z_hist": z_hist,
            "zbb_hist": zbb_hist,
            "x_aud_t": x_aud_t,
            "x_phn_t": x_phn_t,
        }


# =============================================================================
# 2. 局所損失 & 勾配計算 (すべて 1 発話あたりのフレーム総和スケールで正規化)
# =============================================================================
def _causal_cpc_loss_and_grad(
    h_k: torch.Tensor,              # (B, T_f, H)
    tgt_k: torch.Tensor,            # (B, T_f, D_tgt)
    mask_f: torch.Tensor,           # (B, T_f)
    lengths: torch.Tensor,          # (B,)
    pred_heads: nn.ModuleList,
    horizons: Tuple[int, ...],
    tau: float,
    neg_intra: int,
    neg_cross: int,
    guard: int,
    weight: float,
    train: bool,
) -> Tuple[float, float, torch.Tensor]:
    B, T_f, _ = h_k.shape
    dev = h_k.device
    h_leaf = h_k.detach().requires_grad_(train)
    tgt_norm = F.normalize(tgt_k.detach(), dim=-1, eps=1e-8)

    valid_mask = mask_f > 0.5
    flat_tgt = tgt_norm[valid_mask]
    n_total = int(flat_tgt.size(0))

    total_loss_sum = torch.tensor(0.0, device=dev)
    total_pairs = 0
    total_correct = 0

    for h_idx, delta in enumerate(horizons):
        preds = F.normalize(pred_heads[h_idx](h_leaf), dim=-1, eps=1e-8)
        for b in range(B):
            L_b = int(lengths[b].item())
            if L_b <= delta + 2 * guard + 2:
                continue
            M = L_b - delta
            t_pos = torch.arange(delta, L_b, device=dev)
            lo = torch.clamp(t_pos - guard, min=0)
            hi = torch.clamp(t_pos + guard + 1, max=L_b)
            excl = hi - lo
            avail = L_b - excl

            pred_b = preds[b, :M]
            tgt_b = tgt_norm[b, :L_b]
            pos_sim = (pred_b * tgt_b[t_pos]).sum(dim=-1, keepdim=True)

            sims = [pos_sim]
            if neg_intra > 0:
                u = torch.rand((M, neg_intra), device=dev)
                nidx = (u * avail.unsqueeze(1).float()).long()
                nidx = torch.where(nidx >= lo.unsqueeze(1), nidx + excl.unsqueeze(1), nidx).clamp(max=L_b - 1)
                sims.append(torch.einsum("md,mnd->mn", pred_b, tgt_b[nidx]))
            if neg_cross > 0 and n_total > 1:
                cidx = torch.randint(0, n_total, (M, neg_cross), device=dev)
                sims.append(torch.einsum("md,mnd->mn", pred_b, flat_tgt[cidx]))

            logits = torch.cat(sims, dim=-1) / tau
            labels = torch.zeros(M, dtype=torch.long, device=dev)
            total_loss_sum = total_loss_sum + F.cross_entropy(logits, labels, reduction="sum")
            total_correct += int((logits.argmax(dim=-1) == 0).sum().item())
            total_pairs += M

    if total_pairs == 0:
        return 0.0, 0.0, torch.zeros_like(h_k)

    # Utterance-sum scale (averaged over horizons and batch) to match c_reg scale
    loss_for_grad = (weight / (float(B) * float(len(horizons)))) * total_loss_sum
    if train:
        loss_for_grad.backward()
        d_h = h_leaf.grad.detach() * mask_f.unsqueeze(-1)
    else:
        d_h = torch.zeros_like(h_k)

    return float(total_loss_sum.item()) / float(total_pairs), float(total_correct) / float(total_pairs), d_h


def _cross_modal_align_loss_and_grad(
    h_src: torch.Tensor,            # (B, T_f, H) phoneme-clamped representation
    h_tgt: torch.Tensor,            # (B, T_f, D_tgt) audio-clamped target (or fbank)
    mask_f: torch.Tensor,           # (B, T_f)
    lengths: torch.Tensor,          # (B,)
    proj_head: nn.Linear,
    tau: float,
    neg_intra: int,
    neg_cross: int,
    guard: int,
    weight: float,
    train: bool,
) -> Tuple[float, float, torch.Tensor]:
    """Same-frame InfoNCE aligning h_src(t) -> h_tgt(t) across modalities."""
    B, T_f, _ = h_src.shape
    dev = h_src.device
    h_leaf = h_src.detach().requires_grad_(train)
    preds = F.normalize(proj_head(h_leaf), dim=-1, eps=1e-8)
    tgt_norm = F.normalize(h_tgt.detach(), dim=-1, eps=1e-8)

    valid_mask = mask_f > 0.5
    flat_tgt = tgt_norm[valid_mask]
    n_total = int(flat_tgt.size(0))

    total_loss_sum = torch.tensor(0.0, device=dev)
    total_pairs = 0
    total_correct = 0

    for b in range(B):
        L_b = int(lengths[b].item())
        if L_b <= 2 * guard + 2:
            continue
        t_pos = torch.arange(L_b, device=dev)
        lo = torch.clamp(t_pos - guard, min=0)
        hi = torch.clamp(t_pos + guard + 1, max=L_b)
        excl = hi - lo
        avail = L_b - excl

        pred_b = preds[b, :L_b]
        tgt_b = tgt_norm[b, :L_b]
        pos_sim = (pred_b * tgt_b).sum(dim=-1, keepdim=True)

        sims = [pos_sim]
        if neg_intra > 0:
            u = torch.rand((L_b, neg_intra), device=dev)
            nidx = (u * avail.unsqueeze(1).float()).long()
            nidx = torch.where(nidx >= lo.unsqueeze(1), nidx + excl.unsqueeze(1), nidx).clamp(max=L_b - 1)
            sims.append(torch.einsum("md,mnd->mn", pred_b, tgt_b[nidx]))
        if neg_cross > 0 and n_total > 1:
            cidx = torch.randint(0, n_total, (L_b, neg_cross), device=dev)
            sims.append(torch.einsum("md,mnd->mn", pred_b, flat_tgt[cidx]))

        logits = torch.cat(sims, dim=-1) / tau
        labels = torch.zeros(L_b, dtype=torch.long, device=dev)
        total_loss_sum = total_loss_sum + F.cross_entropy(logits, labels, reduction="sum")
        total_correct += int((logits.argmax(dim=-1) == 0).sum().item())
        total_pairs += L_b

    if total_pairs == 0:
        return 0.0, 0.0, torch.zeros_like(h_src)

    loss_for_grad = (weight / float(B)) * total_loss_sum
    if train:
        loss_for_grad.backward()
        d_h = h_leaf.grad.detach() * mask_f.unsqueeze(-1)
    else:
        d_h = torch.zeros_like(h_src)

    return float(total_loss_sum.item()) / float(total_pairs), float(total_correct) / float(total_pairs), d_h


def _apply_local_eprop_update(
    model: BiCycleHCPNetwork,
    optimizer: torch.optim.Optimizer,
    dyn: Dict[str, object],
    d_h_list: List[torch.Tensor],
    grad_clip: float,
) -> None:
    cfg = model.cfg
    L = model.n_layers
    m_seq_t: torch.Tensor = dyn["m_seq_t"]          # type: ignore
    valid_steps: torch.Tensor = dyn["valid_steps"]  # type: ignore
    spike_counts: List[torch.Tensor] = dyn["spike_counts"]  # type: ignore
    psi_hist: List[torch.Tensor] = dyn["psi_hist"]  # type: ignore
    b_hist: List[torch.Tensor] = dyn["b_hist"]      # type: ignore
    z_hist: List[torch.Tensor] = dyn["z_hist"]      # type: ignore
    zbb_hist: List[torch.Tensor] = dyn["zbb_hist"]  # type: ignore
    x_aud_t: Optional[torch.Tensor] = dyn["x_aud_t"]  # type: ignore
    x_phn_t: Optional[torch.Tensor] = dyn["x_phn_t"]  # type: ignore

    T, B = m_seq_t.shape
    dev, dt = m_seq_t.device, m_seq_t.dtype

    with torch.no_grad():
        for k in range(L):
            layer = model.layers[k]
            if k == 0:
                u_bot_hist = x_aud_t if x_aud_t is not None else torch.zeros((T, B, cfg.n_in), device=dev, dtype=dt)
            else:
                u_bot_hist = zbb_hist[k - 1]

            if k < L - 1:
                u_fb_hist = zbb_hist[k + 1] if layer.fb_gain > 0.0 else None
            else:
                u_fb_hist = x_phn_t if (x_phn_t is not None and layer.fb_gain > 0.0) else None

            g_rec, g_bot, g_fb = layer.compute_local_eprop_grads(
                d_h_frame=d_h_list[k],
                u_bot_hist=u_bot_hist,
                u_fb_hist=u_fb_hist,
                m_seq_t=m_seq_t,
                valid_steps=valid_steps,
                psi_hist=psi_hist[k],
                b_hist=b_hist[k],
                z_hist=z_hist[k],
                zbb_hist=zbb_hist[k],
                spike_count=spike_counts[k],
                repeat_steps=cfg.frame_repeat_steps,
                c_reg=cfg.c_reg,
                f_target=cfg.f_target_per_step,
            )
            layer.w_rec.grad = g_rec
            layer.w_bottom.grad = g_bot
            if g_fb is not None:
                layer.w_fb.grad = g_fb

        trainable = [p for p in model.parameters() if p.grad is not None]
        if grad_clip > 0.0 and trainable:
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        optimizer.step()

        for layer in model.layers:
            layer.w_rec.mul_(layer.rec_mask)
            layer.w_fb.mul_(layer.fb_mask)


# =============================================================================
# 3. 1 バッチの交互クランプ学習 (Phase A: Audio Clamp -> Phase B: Phoneme Clamp)
# =============================================================================
def run_batch_bicycle_hcp(
    model: BiCycleHCPNetwork,
    optimizer: Optional[torch.optim.Optimizer],
    features: torch.Tensor,
    mask_f: torch.Tensor,
    lengths: torch.Tensor,
    labels_61: torch.Tensor,
    phn61_to_39: torch.Tensor,
    device: torch.device,
    train: bool = True,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    cfg = model.cfg
    L = model.n_layers
    B, T_f, _ = features.shape

    feats_dev = features.to(device=device, dtype=torch.float32)
    mask_dev = mask_f.to(device=device, dtype=torch.float32)
    lens_dev = lengths.to(device=device, dtype=torch.long)
    lbl61_dev = labels_61.to(device=device, dtype=torch.long)
    lbl39_dev = phn61_to_39[lbl61_dev]
    phn_onehot = F.one_hot(lbl61_dev, num_classes=cfg.n_phonemes).float() * mask_dev.unsqueeze(-1)

    # -------------------------------------------------------------------------
    # Phase A: Audio Clamped (bottom=audio, top=free 0)
    # -------------------------------------------------------------------------
    if train and optimizer is not None:
        optimizer.zero_grad(set_to_none=True)

    dyn_a = model.forward_dynamics(
        audio_features=feats_dev,
        phoneme_onehot=None,
        mask_f=mask_dev,
        save_for_eprop=train,
    )
    h_aud: List[torch.Tensor] = dyn_a["h_100"]  # type: ignore
    fr_a: List[float] = dyn_a["fr_hz"]          # type: ignore

    d_h_a: List[torch.Tensor] = [torch.zeros_like(h_aud[k]) for k in range(L)]
    cpc_losses: List[float] = []
    cpc_accs: List[float] = []

    for k in range(L):
        tgt_k = feats_dev if k == 0 else h_aud[k - 1]
        l_k, a_k, dh_k = _causal_cpc_loss_and_grad(
            h_k=h_aud[k],
            tgt_k=tgt_k,
            mask_f=mask_dev,
            lengths=lens_dev,
            pred_heads=model.cpc_heads[k],
            horizons=cfg.cpc_horizons[k],
            tau=cfg.cpc_temperature,
            neg_intra=cfg.cpc_neg_intra,
            neg_cross=cfg.cpc_neg_cross,
            guard=cfg.cpc_neg_guard,
            weight=cfg.lambda_cpc,
            train=train,
        )
        cpc_losses.append(l_k)
        cpc_accs.append(a_k)
        d_h_a[k] = d_h_a[k] + dh_k

    # Top-layer phoneme prediction CE (anchors top layer toward linguistic space)
    cls_loss_val = 0.0
    cls_acc39_val = 0.0
    valid_frames = float(mask_dev.sum().item())
    if cfg.lambda_cls > 0.0 and valid_frames > 0.0:
        h_top_leaf = h_aud[L - 1].detach().requires_grad_(train)
        logits_phn = model.phn_cls_head(h_top_leaf)  # (B, T_f, 61)
        ce_per_frame = F.cross_entropy(
            logits_phn.reshape(-1, cfg.n_phonemes),
            lbl61_dev.reshape(-1),
            reduction="none",
        ).view(B, T_f) * mask_dev
        ce_sum = ce_per_frame.sum()
        cls_loss_val = float(ce_sum.item()) / valid_frames

        pred61 = logits_phn.argmax(dim=-1)
        pred39 = phn61_to_39[pred61]
        cls_acc39_val = float(((pred39 == lbl39_dev) & (mask_dev > 0.5)).sum().item()) / valid_frames

        if train:
            ((cfg.lambda_cls / float(B)) * ce_sum).backward()
            d_h_a[L - 1] = d_h_a[L - 1] + h_top_leaf.grad.detach() * mask_dev.unsqueeze(-1)

    if train and optimizer is not None:
        _apply_local_eprop_update(model, optimizer, dyn_a, d_h_a, grad_clip)

    # Detach Phase A representations as cross-modal alignment targets for Phase B
    h_aud_targets = [h.detach() for h in h_aud]

    # -------------------------------------------------------------------------
    # Phase B: Phoneme Clamped (bottom=free 0, top=phoneme one-hot)
    # -------------------------------------------------------------------------
    align_losses: List[float] = [0.0 for _ in range(L)]
    align_accs: List[float] = [0.0 for _ in range(L)]
    td_aud_loss_val = 0.0
    td_aud_acc_val = 0.0
    fr_b: List[float] = [0.0 for _ in range(L)]

    if cfg.use_phoneme_clamp:
        if train and optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        dyn_b = model.forward_dynamics(
            audio_features=None,
            phoneme_onehot=phn_onehot,
            mask_f=mask_dev,
            save_for_eprop=train,
        )
        h_phn: List[torch.Tensor] = dyn_b["h_100"]  # type: ignore
        fr_b = dyn_b["fr_hz"]                       # type: ignore
        d_h_b: List[torch.Tensor] = [torch.zeros_like(h_phn[k]) for k in range(L)]

        # Align phoneme-driven feature space to audio-driven feature space in every layer
        if cfg.lambda_align > 0.0:
            for k in range(L):
                al_l, al_a, dh_al = _cross_modal_align_loss_and_grad(
                    h_src=h_phn[k],
                    h_tgt=h_aud_targets[k],
                    mask_f=mask_dev,
                    lengths=lens_dev,
                    proj_head=model.align_heads[k],
                    tau=cfg.cpc_temperature,
                    neg_intra=cfg.cpc_neg_intra,
                    neg_cross=cfg.cpc_neg_cross,
                    guard=cfg.cpc_neg_guard,
                    weight=cfg.lambda_align,
                    train=train,
                )
                align_losses[k] = al_l
                align_accs[k] = al_a
                d_h_b[k] = d_h_b[k] + dh_al

        # Top-down acoustic prediction from L1 (phoneme -> L3 -> L2 -> L1 -> acoustic fbank)
        if cfg.lambda_td_aud > 0.0:
            td_l, td_a, dh_td = _cross_modal_align_loss_and_grad(
                h_src=h_phn[0],
                h_tgt=feats_dev,
                mask_f=mask_dev,
                lengths=lens_dev,
                proj_head=model.td_aud_head,
                tau=cfg.cpc_temperature,
                neg_intra=cfg.cpc_neg_intra,
                neg_cross=cfg.cpc_neg_cross,
                guard=cfg.cpc_neg_guard,
                weight=cfg.lambda_td_aud,
                train=train,
            )
            td_aud_loss_val = td_l
            td_aud_acc_val = td_a
            d_h_b[0] = d_h_b[0] + dh_td

        if train and optimizer is not None:
            _apply_local_eprop_update(model, optimizer, dyn_b, d_h_b, grad_clip)

    return {
        "cpc_loss": float(np.mean(cpc_losses)),
        "cpc_acc": float(np.mean(cpc_accs)),
        "cls_loss": cls_loss_val,
        "cls_acc39": cls_acc39_val,
        "align_loss": float(np.mean(align_losses)),
        "align_acc": float(np.mean(align_accs)),
        "td_aud_loss": td_aud_loss_val,
        "td_aud_acc": td_aud_acc_val,
        "fr_a_l1": fr_a[0],
        "fr_a_l2": fr_a[min(1, L - 1)],
        "fr_a_l3": fr_a[L - 1],
        "fr_b_l1": fr_b[0],
        "fr_b_l3": fr_b[L - 1],
    }


def run_epoch(
    model: BiCycleHCPNetwork,
    loader: DataLoader,
    optimizer: Optional[torch.optim.Optimizer],
    phn61_to_39: torch.Tensor,
    device: torch.device,
    grad_clip: float = 1.0,
    log_every: int = 50,
) -> Dict[str, float]:
    is_train = optimizer is not None
    acc: Dict[str, float] = {}
    n_b = 0
    t0 = time.time()

    for b_idx, batch in enumerate(loader, start=1):
        res = run_batch_bicycle_hcp(
            model=model,
            optimizer=optimizer,
            features=batch["features"],
            mask_f=batch["mask"],
            lengths=batch["input_lengths"],
            labels_61=batch["frame_labels_61"],
            phn61_to_39=phn61_to_39,
            device=device,
            train=is_train,
            grad_clip=grad_clip,
        )
        for k, v in res.items():
            acc[k] = acc.get(k, 0.0) + v
        n_b += 1

        if is_train and (b_idx % log_every == 0 or b_idx == len(loader)):
            el = time.time() - t0
            print(
                f"    [{b_idx:04d}/{len(loader):04d}] ({el/b_idx:.2f}s/b) | "
                f"CPC:{res['cpc_loss']:.3f}({res['cpc_acc']*100:.1f}%) | "
                f"Cls39:{res['cls_acc39']*100:.1f}% | "
                f"Align:{res['align_loss']:.3f}({res['align_acc']*100:.1f}%) | "
                f"FR_A({res['fr_a_l1']:.1f},{res['fr_a_l2']:.1f},{res['fr_a_l3']:.1f}) "
                f"FR_B(L1:{res['fr_b_l1']:.1f},L3:{res['fr_b_l3']:.1f})"
            )

    summary = {k: v / max(1, n_b) for k, v in acc.items()}
    summary["elapsed_sec"] = time.time() - t0
    return summary


def compute_scheduled_lr(base_lr: float, epoch: int, lr_decay_every: int, lr_decay: float) -> float:
    if lr_decay_every <= 0:
        return base_lr
    return base_lr * (lr_decay ** ((epoch - 1) // lr_decay_every))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BiCycle-HCP E-prop (Feedback Cycle + Alternating Audio/Phoneme Clamp).")
    parser.add_argument("--timit_dir", type=str, required=True)
    parser.add_argument("--hpeprop_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--feature_type", type=str, default="fbank", choices=["fbank", "mfcc"])
    parser.add_argument("--n_layers", type=int, default=3)
    parser.add_argument("--n_hidden", type=int, default=512)
    parser.add_argument("--fb_gain", type=float, default=0.3)
    parser.add_argument("--phn_in_gain", type=float, default=1.5)
    parser.add_argument("--rec_sparsity", type=float, default=0.9)
    parser.add_argument("--fb_sparsity", type=float, default=0.9)
    parser.add_argument("--c_reg", type=float, default=10.0)
    parser.add_argument("--f_target_hz", type=float, default=30.0)
    parser.add_argument("--lambda_cpc", type=float, default=1.0)
    parser.add_argument("--lambda_cls", type=float, default=0.5)
    parser.add_argument("--lambda_align", type=float, default=1.0)
    parser.add_argument("--lambda_td_aud", type=float, default=0.5)
    parser.add_argument("--no_phoneme_clamp", action="store_true", help="Disable Phase B phoneme clamping")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr_decay_every", type=int, default=7)
    parser.add_argument("--lr_decay", type=float, default=0.5)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--save_every", type=int, default=5)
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
    n_phonemes = int(phn_meta["num_classes_61"])  # 61
    phn61_to_39 = torch.from_numpy(phn_meta["phn61_to_39"]).to(device=device, dtype=torch.long)

    train_set = TimitDataset(args.timit_dir, split="train", feature_type=args.feature_type)
    dev_set = TimitDataset(args.timit_dir, split="develop", feature_type=args.feature_type)

    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        collate_fn=timit_collate_fn, num_workers=2, pin_memory=(device.type == "cuda"), generator=gen,
    )
    dev_loader = DataLoader(
        dev_set, batch_size=args.batch_size, shuffle=False,
        collate_fn=timit_collate_fn, num_workers=2, pin_memory=(device.type == "cuda"),
    )

    resume_ckpt = None
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = BiCycleHCPConfig.from_dict(resume_ckpt["config"])
    else:
        cfg = BiCycleHCPConfig(
            n_in=train_set.feature_dim,
            n_phonemes=n_phonemes,
            n_layers=args.n_layers,
            n_hidden=args.n_hidden,
            rec_sparsity=args.rec_sparsity,
            fb_sparsity=args.fb_sparsity,
            fb_gain=args.fb_gain,
            phn_in_gain=args.phn_in_gain,
            c_reg=args.c_reg,
            f_target_hz=args.f_target_hz,
            lambda_cpc=args.lambda_cpc,
            lambda_cls=args.lambda_cls,
            lambda_align=args.lambda_align,
            lambda_td_aud=args.lambda_td_aud,
            use_phoneme_clamp=(not args.no_phoneme_clamp),
        )

    model = BiCycleHCPNetwork(cfg).to(device)
    p_info = model.count_params()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, eps=1e-5, weight_decay=args.weight_decay
    )

    start_epoch = 1
    best_score = float("inf")
    history: List[Dict] = []

    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state_dict"])
        if "optimizer_state_dict" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        best_score = float(resume_ckpt.get("best_score", float("inf")))
        hist_path = os.path.join(args.save_dir, "history.json")
        if os.path.isfile(hist_path):
            with open(hist_path, "r", encoding="utf-8") as f:
                history = json.load(f)
            history = [h for h in history if int(h.get("epoch", 0)) < start_epoch]
        print(f"[Resumed] Loaded {args.resume} (epoch={start_epoch - 1}). Continuing -> {args.epochs:02d}.")
    else:
        print(
            f"Initialized BiCycle-HCP {cfg.n_layers}L{cfg.n_hidden} on {device} | "
            f"encoder_nonzero={p_info['encoder_nonzero']:,} ({p_info['encoder_nonzero']/1e6:.2f}M) | "
            f"fb_gain={cfg.fb_gain}, phn_in_gain={cfg.phn_in_gain}, phn_clamp={cfg.use_phoneme_clamp} | "
            f"tau_mem={[round(x,1) for x in cfg.tau_mems]}, tau_alif={[round(x,1) for x in cfg.tau_alifs]}"
        )

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "task": "bicycle_hcp_feedback_and_alternating_clamp",
        "timit_dir": os.path.abspath(args.timit_dir),
        "params": p_info,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "config": asdict(cfg),
    }
    with open(os.path.join(args.save_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    for ep in range(start_epoch, args.epochs + 1):
        lr_now = compute_scheduled_lr(args.lr, ep, args.lr_decay_every, args.lr_decay)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        print(f"\n--- Epoch {ep:02d}/{args.epochs:02d} (lr={lr_now:.2e}) ---")
        tr = run_epoch(model, train_loader, optimizer, phn61_to_39, device, grad_clip=args.grad_clip)
        dv = run_epoch(model, dev_loader, None, phn61_to_39, device, grad_clip=args.grad_clip)

        # Selection criterion: combined dev CPC + cls + align loss
        dev_score = dv["cpc_loss"] + 0.5 * dv["cls_loss"] + 0.5 * dv["align_loss"]
        is_best = dev_score < best_score
        if is_best:
            best_score = dev_score

        ckpt_payload = {
            "epoch": ep,
            "config": asdict(cfg),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "dev_score": dev_score,
            "best_score": best_score,
            "dev_metrics": dv,
            "params": p_info,
        }
        torch.save(ckpt_payload, os.path.join(args.save_dir, "last_model.pt"))
        if is_best:
            torch.save(ckpt_payload, os.path.join(args.save_dir, "best_model.pt"))
        if args.save_every > 0 and ep % args.save_every == 0:
            torch.save(ckpt_payload, os.path.join(args.save_dir, f"epoch_{ep:02d}.pt"))

        rec = {"epoch": ep, "lr": lr_now, "train": tr, "dev": dv, "dev_score": dev_score, "is_best": is_best}
        history.append(rec)
        with open(os.path.join(args.save_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

        tot_min = (tr["elapsed_sec"] + dv["elapsed_sec"]) / 60.0
        print(
            f"Epoch {ep:02d}/{args.epochs:02d} ({tot_min:.2f} min) | "
            f"Train CPC:{tr['cpc_loss']:.3f}({tr['cpc_acc']*100:.1f}%), Cls39:{tr['cls_acc39']*100:.1f}%, Align:{tr['align_acc']*100:.1f}% | "
            f"Dev CPC:{dv['cpc_loss']:.3f}({dv['cpc_acc']*100:.1f}%), Cls39:{dv['cls_acc39']*100:.1f}%, Align:{dv['align_acc']*100:.1f}% "
            f"{'[BEST]' if is_best else ''}"
        )

    print(f"\n[Done] Best checkpoint saved to: {os.path.join(args.save_dir, 'best_model.pt')} (best_score={best_score:.4f})")


if __name__ == "__main__":
    main()
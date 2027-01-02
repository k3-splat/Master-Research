#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BiCycle-HCP v2.2: Strict Concept-Driven (Grounded Wake-Sleep) Bidirectional
Audio-Linguistic SNN with Strictly Local E-prop & Intrinsic Plasticity
(NO BPTT, NO Inter-Layer Backpropagation).

Core Mechanisms:
  1) Strict Wake-Sleep Path & Parameter-Ownership Separation:
     - Phase B (Sleep / Concept-Driven Pure Top-Down Generation):
         * Dynamics: ALL bottom-up currents disabled (I_bot = 0 for all layers),
           discrete language ports clamped (phonemes / Stage-2 words),
           top-down gain = fb_gain_b (default 0.8), intrinsic bias = i_bias_b.
         * Exclusive Ownership (Updated ONLY in Phase B / C):
           W_fb (unit row-L2 WeightNorm), W_rec, W_phn_in, W_lex, W_skip,
           i_bias_b, td_aud_head, ntp_head.
         * Local Losses:
           - L1: Top-down acoustic grounding (td_aud InfoNCE: h_lang[0] -> fbank)
           - L2..L: Unified W_fb hierarchical future CPC
           - L4 (Stage 2): Next-Token Prediction CE
     - Phase A (Wake / Audio Recognition — 100% identical to inference):
         * Dynamics: Full bidirectional closed loop (Thalamic Gate + RMS-scaled
           error circulation + top-down feedback with fb_gain_a = 0.3),
           discrete ports = 0, intrinsic bias = i_bias.
         * Exclusive Ownership (Updated ONLY in Phase A):
           W_bottom, Thalamic Gate (w_gate_l1, w_gate_top, b_gate),
           i_bias, l1_cpc_heads, phn_cls_head. (W_fb and W_rec are FROZEN.)
         * Local Losses:
           - L1: fbank multi-horizon CPC (1.0) + weak A->B align (0.25)
           - L2..L: Direct A->B concept alignment (1.0, identity coord system)
           - Phoneme layer: Auxiliary phoneme CE (0.5)
           - Mid-layer FB-CPC in Phase A = 0.0 by default (W_fb is Phase B owned).
     - Phase C (Text-Only Inner Speech, Stage 2):
         Pure top-down Sleep phase (I_bot = 0, fb_gain_b, i_bias_b) with discrete token IDs.
  2) Intrinsic Plasticity Homeostasis Separation:
     Firing-rate regularization L_reg = c_reg * (f_av - f_target) is decoupled from
     synaptic weights and applied EXCLUSIVELY to per-neuron learnable bias vectors
     (i_bias for Phase A/inference, i_bias_b for Phase B/C) via exact local E-prop
     adjoint accumulation. Synaptic weights receive pure task gradients (L_task only),
     preventing Rank-1 excitatory phase transitions.
  3) Dense Unified W_fb with Fixed Unit Row-L2 Weight Normalization:
     W_fb_eff = W_fb / ||W_fb||_2; exact tangent-space projection in local E-prop.
  4) RMS-Scaled Residual Error Circulation & Stabilized Thalamic Gate:
     u_bot_{k+1} = zbb_k + err_beta * rms(zbb_k) * tanh(LN(zbb_k) - LN(h_hat_k)),
     g^t = 1 + 0.5 * tanh(W_g1 zbb_1 + W_gtop zbb_L + b_g) in (0.5, 1.5).

Stage 1 Example (3L512, TIMIT phonemes):
    python3 Code/comparison_basemodel/src/train_bicycle_hcp_v2.py \
        --timit_dir Code/HP_E-prop/data/processed/timit_v1 \
        --hpeprop_dir Code/HP_E-prop \
        --save_dir Code/comparison_basemodel/runs/bicycle_hcp_v2_2_3L512_timit_20ep \
        --n_layers 3 --n_hidden 512 --fb_sparsity 0.0 --fb_gain_a 0.3 --fb_gain_b 0.8 \
        --err_beta 0.2 --use_thalamic_gate --use_unified_fb_cpc --fb_weight_norm \
        --strict_wake_sleep --intrinsic_plasticity \
        --lambda_td_aud 1.0 --lambda_cpc_b 1.0 --lambda_cpc_l1 1.0 \
        --lambda_cpc_a_mid 0.0 --lambda_align_a2b 1.0 --align_l1_scale 0.25 \
        --lambda_align_b2a 0.0 --align_a2b_warmup_epochs 2 \
        --epochs 20 --batch_size 16 --lr 0.0005 --device cuda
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
# 1. Config & BiCycle-HCP v2.2 Network
# =============================================================================
@dataclass
class BiCycleHCPv2Config:
    n_in: int = 123
    n_phonemes: int = 61
    vocab_size: int = 0               # >0 enables Stage-2 L4 discrete lexical port + NTP
    n_layers: int = 3
    n_hidden: int = 512
    phoneme_layer_idx: int = -1       # -1: auto (L-1 for <=3 layers, 1 [L2/STG] for >=4 layers)
    alif_ratio_min: float = 0.5
    alif_ratio_max: float = 0.8
    rec_sparsity: float = 0.9
    fb_sparsity: float = 0.0          # v2.2: dense W_fb by default for rich top-down generation
    skip_sparsity: float = 0.95
    fb_gain: float = 0.3              # Phase A (Wake) & inference top-down feedback gain
    fb_gain_b: float = 0.8            # Phase B (Sleep) & Phase C (text-only) top-down feedback gain
    skip_gain: float = 0.0            # Long-range skip feedback gain (top -> phoneme_layer_idx)
    err_beta: float = 0.2             # RMS-scaled residual error circulation gain
    phn_in_gain: float = 1.5          # Discrete phoneme clamp gain
    lex_in_gain: float = 1.5          # Discrete lexical (word/subword) clamp gain (Stage 2)
    use_thalamic_gate: bool = True    # Stabilized top-down gain modulation before L1
    use_unified_fb_cpc: bool = True   # Share W_fb as the single predictor matrix for L2..L
    fb_weight_norm: bool = True       # Row-L2 unit-norm Weight Normalization on W_fb
    strict_wake_sleep: bool = True    # Phase B: I_bot=0 & owns (W_fb, W_rec); Phase A: owns (W_bot, Gate)
    intrinsic_plasticity: bool = True # Route L_reg exclusively to learnable per-neuron i_bias
    i_bias_min: float = -0.2          # Safety lower clamp for learnable i_bias
    i_bias_max: float = 0.2           # Safety upper clamp for learnable i_bias
    align_use_proj: bool = False      # False = direct cosine (shared coord system), True = linear proj
    dt: float = 1.0
    frame_repeat_ms: float = 5.0
    refractory_ms: float = 5.0
    tau_mem_min: float = 10.0
    tau_mem_max: float = 40.0
    tau_alif_min: float = 100.0
    tau_alif_max: float = 300.0       # Set 1200.0 for Stage 2 (4L512)
    tau_r: float = 2.0
    tau_d_min: float = 5.0
    tau_d_max: float = 5.0            # Optional hierarchical synaptic decay (e.g., 5.0 -> 20.0)
    v_th: float = 0.6
    beta_val: float = 0.07
    i_bias: float = 0.02              # Initial value for per-neuron learnable bias
    gamma_d: float = 0.3
    input_scale: float = 1.0
    c_reg: float = 10.0
    f_target_hz: float = 30.0
    cpc_temperature: float = 0.1
    cpc_neg_intra: int = 16
    cpc_neg_cross: int = 16
    cpc_neg_guard: int = 4
    # Concept-Driven Wake-Sleep loss weights
    lambda_td_aud: float = 1.0        # Phase B: L1 top-down acoustic grounding (h_lang[0] -> fbank)
    lambda_cpc_b: float = 1.0         # Phase B: L2..L unified W_fb hierarchical CPC
    lambda_cpc_l1: float = 1.0        # Phase A: L1 fbank multi-horizon CPC
    lambda_cpc_a_mid: float = 0.0     # Phase A: L2..L aux FB-CPC (0.0 in strict Wake-Sleep)
    lambda_cls: float = 0.5           # Phase A: Auxiliary phoneme CE at phoneme_layer_idx
    lambda_align_a2b: float = 1.0     # Phase A: Primary A->B alignment to Phase B concept space
    align_l1_scale: float = 0.25      # Relative A->B weight at L1 (preserves continuous acoustics)
    align_a2b_warmup_epochs: int = 2  # Gentle linear ramp for A->B over initial epochs
    lambda_align_b2a: float = 0.0     # Phase B: Optional B->A alignment (0.0 = pure concept-driven)
    lambda_ntp: float = 1.0           # Phase B / C: L4 Next-Token Prediction CE (Stage 2)
    use_phoneme_clamp: bool = True

    @property
    def resolved_phoneme_layer_idx(self) -> int:
        if self.phoneme_layer_idx >= 0:
            return min(self.phoneme_layer_idx, self.n_layers - 1)
        return 1 if self.n_layers >= 4 else (self.n_layers - 1)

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
    def tau_ds(self) -> List[float]:
        return self._logspace(self.tau_d_min, self.tau_d_max)

    @property
    def alif_ratios(self) -> List[float]:
        return self._linspace(self.alif_ratio_min, self.alif_ratio_max)

    @property
    def cpc_horizons(self) -> Tuple[Tuple[int, ...], ...]:
        if self.n_layers == 3:
            return ((4, 6, 8), (6, 9, 12), (8, 12, 16))
        if self.n_layers == 4:
            return ((4, 6, 8), (6, 9, 12), (10, 15, 20), (16, 24, 32))
        out = []
        for k in range(self.n_layers):
            base = 4 + 2 * k
            out.append((base, int(round(base * 1.5)), base * 2))
        return tuple(out)

    @classmethod
    def from_dict(cls, d: Dict) -> "BiCycleHCPv2Config":
        d_copy = dict(d)
        if "tau_d" in d_copy and "tau_d_min" not in d_copy:
            d_copy["tau_d_min"] = float(d_copy["tau_d"])
            d_copy["tau_d_max"] = float(d_copy["tau_d"])
        valid = {k: v for k, v in d_copy.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class BiCycleV2CorticalLayer(nn.Module):
    """
    Single cortical layer with:
      - Bottom-up weights w_bottom (H, n_bot)          [Phase A owned]
      - Sparse recurrent weights w_rec (H, H)          [Phase B owned in strict Wake-Sleep]
      - Adjacent top-down feedback/prediction w_fb     [Phase B owned, unit row-L2 norm]
      - Optional long-range skip feedback w_skip       [Phase B owned]
      - Optional discrete phoneme clamp w_phn_in       [Phase B owned]
      - Optional discrete lexical clamp w_lex          [Phase B / C owned]
      - Per-neuron learnable intrinsic bias i_bias     [Phase A / inference homeostasis]
      - Per-neuron learnable intrinsic bias i_bias_b   [Phase B / C homeostasis]
    """

    def __init__(
        self,
        n_bot: int,
        n_hidden: int,
        alif_ratio: float,
        tau_mem: float,
        tau_alif: float,
        tau_d: float,
        has_fb: bool,
        has_skip: bool,
        has_phn_port: bool,
        has_lex_port: bool,
        cfg: BiCycleHCPv2Config,
    ) -> None:
        super().__init__()
        self.n_bot = n_bot
        self.n_hidden = n_hidden
        self.has_fb = has_fb
        self.has_skip = has_skip
        self.has_phn_port = has_phn_port
        self.has_lex_port = has_lex_port
        self.fb_weight_norm = bool(cfg.fb_weight_norm)
        self.intrinsic_plasticity = bool(cfg.intrinsic_plasticity)
        self.i_bias_min = float(cfg.i_bias_min)
        self.i_bias_max = float(cfg.i_bias_max)

        self.alpha = math.exp(-cfg.dt / tau_mem)
        self.rho = math.exp(-cfg.dt / tau_alif)
        self.decay_r = math.exp(-cfg.dt / cfg.tau_r)
        self.decay_d = math.exp(-cfg.dt / tau_d)
        self.syn_scale = 1.0 / (cfg.tau_r * tau_d)
        self.v_th = cfg.v_th
        self.gamma_d = cfg.gamma_d
        self.refractory_steps = cfg.refractory_steps
        self.fb_gain = cfg.fb_gain if has_fb else 0.0
        self.skip_gain = cfg.skip_gain if has_skip else 0.0
        self.phn_in_gain = cfg.phn_in_gain if has_phn_port else 0.0
        self.lex_in_gain = cfg.lex_in_gain if has_lex_port else 0.0

        # Learnable per-neuron intrinsic excitability biases (for firing-rate homeostasis)
        self.i_bias = nn.Parameter(
            torch.full((n_hidden,), float(cfg.i_bias), dtype=torch.float32),
            requires_grad=self.intrinsic_plasticity,
        )
        if cfg.strict_wake_sleep and self.intrinsic_plasticity:
            self.i_bias_b = nn.Parameter(
                torch.full((n_hidden,), float(cfg.i_bias), dtype=torch.float32),
                requires_grad=True,
            )
        else:
            self.i_bias_b = None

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
        eff_rec_fan = max(1.0, float(rec_mask.sum().item()) / float(n_hidden))
        self.w_rec = nn.Parameter((torch.randn(n_hidden, n_hidden) / math.sqrt(eff_rec_fan)) * rec_mask)
        self.w_bottom = nn.Parameter(torch.randn(n_hidden, n_bot) / math.sqrt(n_bot))

        # Adjacent top-down feedback/prediction matrix W_fb (unit row-L2 norm)
        if has_fb:
            if cfg.fb_sparsity > 0.0:
                fb_mask = (torch.rand(n_hidden, n_hidden) >= cfg.fb_sparsity).float()
            else:
                fb_mask = torch.ones(n_hidden, n_hidden, dtype=torch.float32)
            self.register_buffer("fb_mask", fb_mask)
            eff_fb_fan = max(1.0, float(fb_mask.sum().item()) / float(n_hidden))
            w_fb_init = (torch.randn(n_hidden, n_hidden) / math.sqrt(eff_fb_fan)) * fb_mask
            if self.fb_weight_norm:
                active_rows = fb_mask.sum(dim=-1, keepdim=True) > 0
                row_norm = w_fb_init.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                w_fb_init = torch.where(active_rows, w_fb_init / row_norm, w_fb_init)
            self.w_fb = nn.Parameter(w_fb_init)
        else:
            self.register_buffer("fb_mask", None)
            self.w_fb = None

        # Long-range skip feedback matrix W_skip (top -> phoneme layer)
        if has_skip:
            if cfg.skip_sparsity > 0.0:
                skip_mask = (torch.rand(n_hidden, n_hidden) >= cfg.skip_sparsity).float()
            else:
                skip_mask = torch.ones(n_hidden, n_hidden, dtype=torch.float32)
            self.register_buffer("skip_mask", skip_mask)
            eff_skip_fan = max(1.0, float(skip_mask.sum().item()) / float(n_hidden))
            self.w_skip = nn.Parameter((torch.randn(n_hidden, n_hidden) / math.sqrt(eff_skip_fan)) * skip_mask)
        else:
            self.register_buffer("skip_mask", None)
            self.w_skip = None

        # Discrete phoneme clamp weights
        if has_phn_port:
            self.w_phn_in = nn.Parameter(
                torch.randn(n_hidden, cfg.n_phonemes) / math.sqrt(cfg.n_phonemes)
            )
        else:
            self.w_phn_in = None

        # Discrete lexical clamp weights (embedding lookup)
        if has_lex_port and cfg.vocab_size > 0:
            self.w_lex = nn.Parameter(
                torch.randn(cfg.vocab_size, n_hidden) / math.sqrt(n_hidden)
            )
        else:
            self.w_lex = None

    def get_effective_w_fb(self) -> Optional[torch.Tensor]:
        """Returns effective W_fb (masked, and row-L2 normalized to 1.0 if fb_weight_norm=True)."""
        if self.w_fb is None:
            return None
        w = self.w_fb * self.fb_mask if self.fb_mask is not None else self.w_fb
        if self.fb_weight_norm:
            row_norm = w.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            if self.fb_mask is not None:
                active = self.fb_mask.sum(dim=-1, keepdim=True) > 0
                w = torch.where(active, w / row_norm, torch.zeros_like(w))
            else:
                w = w / row_norm
        return w

    @torch.no_grad()
    def compute_local_eprop_adjoint(
        self,
        d_h_frame: torch.Tensor,      # (B, n_frames, H)
        m_seq_t: torch.Tensor,        # (T, B)
        valid_steps: torch.Tensor,    # (B, 1)
        psi_hist: torch.Tensor,       # (T, B, H)
        b_hist: torch.Tensor,         # (T, B, H)
        z_hist: torch.Tensor,         # (T, B, H)
        spike_count: torch.Tensor,    # (B, H)
        repeat_steps: int,
        c_reg: float,
        f_target: float,
        separate_reg: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Exact neuron-local vector-adjoint Mv (T, B, H) for local e-prop.
        - If `separate_reg=True` (Intrinsic Plasticity):
            Returns `(Mv_task, g_ibias)` where `Mv_task` carries pure task gradients
            (L_tilde only, NO L_reg) for synaptic weights, and `g_ibias` (H,) is the
            exact local E-prop gradient of L_reg wrt per-neuron intrinsic bias.
        - If `separate_reg=False` (Legacy):
            Returns `(Mv_tot, None)` where L_tilde and L_reg are combined.
        """
        T, B, d = psi_hist.shape
        dev, dt = psi_hist.device, psi_hist.dtype

        L_sig_t = d_h_frame.repeat_interleave(repeat_steps, dim=1) / float(repeat_steps)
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

        use_sep = bool(separate_reg and L_reg is not None)
        if use_sep:
            m_v_reg = torch.zeros((B, d), device=dev, dtype=dt)
            m_a_reg = torch.zeros((B, d), device=dev, dtype=dt)
            g_ibias = torch.zeros((d,), device=dev, dtype=dt)
        else:
            m_v_reg = m_a_reg = g_ibias = None

        for s in range(T - 1, -1, -1):
            act_f = m_seq_t[s].unsqueeze(-1)
            new_adj_ebb = (L_sig_t[s] + self.decay_d * adj_ebb) * act_f
            new_adj_qe = (adj_ebb + self.decay_r * adj_qe) * act_f
            L_tilde = self.syn_scale * new_adj_qe
            adj_ebb = new_adj_ebb
            adj_qe = new_adj_qe

            psi_s = psi_hist[s]
            if use_sep:
                # Pure task adjoint for synaptic weights
                L_task = L_tilde * act_f
                tot_mv = (L_task * psi_s + m_v) * act_f
                tot_ma = (-L_task * psi_s * beta + m_a) * act_f
                Mv[s] = tot_mv

                # Separate homeostasis adjoint for per-neuron intrinsic bias
                assert L_reg is not None and m_v_reg is not None and m_a_reg is not None and g_ibias is not None
                L_r = L_reg * act_f
                tot_mv_reg = (L_r * psi_s + m_v_reg) * act_f
                tot_ma_reg = (-L_r * psi_s * beta + m_a_reg) * act_f
                if s > 0:
                    g_ibias.add_(tot_mv_reg.sum(dim=0))
            else:
                L_tot = (L_tilde + L_reg) * act_f if L_reg is not None else (L_tilde * act_f)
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
                if use_sep:
                    m_v_reg = (j_vv * tot_mv_reg + j_av * tot_ma_reg) * act_prev
                    m_a_reg = (j_va * tot_mv_reg + j_aa * tot_ma_reg) * act_prev

        return Mv, g_ibias


class BiCycleHCPv2Network(nn.Module):
    """
    Strict Concept-Driven (Grounded Wake-Sleep) BiCycle-HCP v2.2 SNN with Intrinsic Plasticity.
    Compatible with existing `eval_bicycle_hcp_v2_timit_ctc.py` and
    `extract_bicycle_hcp_v2_podcast.py` (uses `cfg.fb_gain`, `i_bias`, and bidirectional loop at inference).
    """

    def __init__(self, cfg: BiCycleHCPv2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_layers = cfg.n_layers
        self.phn_layer_idx = cfg.resolved_phoneme_layer_idx
        tau_mems = cfg.tau_mems
        tau_alifs = cfg.tau_alifs
        tau_ds = cfg.tau_ds
        alif_ratios = cfg.alif_ratios

        # 1) Stabilized Thalamic Gate (L1 + Top layer -> multiplicative gain in (0.5, 1.5))
        if cfg.use_thalamic_gate:
            self.w_gate_l1 = nn.Parameter(torch.zeros(cfg.n_in, cfg.n_hidden))
            self.w_gate_top = nn.Parameter(torch.zeros(cfg.n_in, cfg.n_hidden))
            self.b_gate = nn.Parameter(torch.zeros(cfg.n_in))
        else:
            self.w_gate_l1 = None
            self.w_gate_top = None
            self.b_gate = None

        # 2) Cortical layers L1..LL
        self.layers = nn.ModuleList()
        for k in range(cfg.n_layers):
            n_bot = cfg.n_in if k == 0 else cfg.n_hidden
            has_fb = (k < cfg.n_layers - 1)
            has_skip = (cfg.skip_gain > 0.0 and k == self.phn_layer_idx and k < cfg.n_layers - 2)
            has_phn_port = (k == self.phn_layer_idx)
            has_lex_port = (k == cfg.n_layers - 1 and cfg.vocab_size > 0)
            self.layers.append(
                BiCycleV2CorticalLayer(
                    n_bot=n_bot,
                    n_hidden=cfg.n_hidden,
                    alif_ratio=alif_ratios[k],
                    tau_mem=tau_mems[k],
                    tau_alif=tau_alifs[k],
                    tau_d=tau_ds[k],
                    has_fb=has_fb,
                    has_skip=has_skip,
                    has_phn_port=has_phn_port,
                    has_lex_port=has_lex_port,
                    cfg=cfg,
                )
            )

        # 3) L1 Fbank CPC heads (Phase A continuous acoustic grounding)
        self.l1_cpc_heads = nn.ModuleList([
            nn.Linear(cfg.n_hidden, cfg.n_in, bias=False) for _ in cfg.cpc_horizons[0]
        ])

        # Fallback separate CPC heads for L2..LL only if unified FB-CPC is disabled
        if not cfg.use_unified_fb_cpc:
            self.sep_cpc_heads = nn.ModuleList([
                nn.ModuleList([
                    nn.Linear(cfg.n_hidden, cfg.n_hidden, bias=False) for _ in cfg.cpc_horizons[k]
                ])
                for k in range(1, cfg.n_layers)
            ])
        else:
            self.sep_cpc_heads = None

        # 4) Auxiliary phoneme readout at phoneme_layer_idx (Phase A)
        self.phn_cls_head = nn.Linear(cfg.n_hidden, cfg.n_phonemes)

        # 5) Optional L4 Next-Token Prediction head (Stage 2)
        if cfg.vocab_size > 0:
            self.ntp_head = nn.Linear(cfg.n_hidden, cfg.vocab_size)
        else:
            self.ntp_head = None

        # 6) Optional cross-modal alignment projection heads (default: identity)
        if cfg.align_use_proj:
            self.align_heads_a2b = nn.ModuleList([
                nn.Linear(cfg.n_hidden, cfg.n_hidden, bias=False) for _ in range(cfg.n_layers)
            ])
            self.align_heads_b2a = nn.ModuleList([
                nn.Linear(cfg.n_hidden, cfg.n_hidden, bias=False) for _ in range(cfg.n_layers)
            ])
        else:
            self.align_heads_a2b = None
            self.align_heads_b2a = None

        # 7) Phase B: Top-down acoustic grounding readout L1 -> fbank
        self.td_aud_head = nn.Linear(cfg.n_hidden, cfg.n_in, bias=False)

    def count_params(self) -> Dict[str, int]:
        enc_nz = 0
        if self.cfg.use_thalamic_gate and self.w_gate_l1 is not None:
            enc_nz += self.w_gate_l1.numel() + self.w_gate_top.numel() + self.b_gate.numel()
        for layer in self.layers:
            enc_nz += int(layer.rec_mask.sum().item())
            enc_nz += layer.w_bottom.numel()
            if layer.intrinsic_plasticity:
                enc_nz += layer.i_bias.numel()
                if layer.i_bias_b is not None:
                    enc_nz += layer.i_bias_b.numel()
            if layer.w_fb is not None and (layer.fb_gain > 0.0 or self.cfg.fb_gain_b > 0.0):
                enc_nz += int(layer.fb_mask.sum().item())
            if layer.w_skip is not None and layer.skip_gain > 0.0:
                enc_nz += int(layer.skip_mask.sum().item())
            if layer.w_phn_in is not None:
                enc_nz += layer.w_phn_in.numel()
            if layer.w_lex is not None:
                enc_nz += layer.w_lex.numel()
        return {"encoder_nonzero": enc_nz}

    @torch.no_grad()
    def forward_dynamics(
        self,
        audio_features: Optional[torch.Tensor],   # (B, n_frames, n_in) or None
        phoneme_onehot: Optional[torch.Tensor],   # (B, n_frames, n_phonemes) or None
        word_ids: Optional[torch.Tensor],         # (B, n_frames) long or None (Stage 2)
        mask_f: torch.Tensor,                     # (B, n_frames)
        save_for_eprop: bool = False,
        fb_gain_override: Optional[float] = None, # None -> cfg.fb_gain (Phase A / inference)
        disable_bottom_up: bool = False,          # True -> I_bot = 0 for all layers (Phase B / C)
    ) -> Dict[str, object]:
        """
        Strictly causal 1 ms dynamics:
          - If `disable_bottom_up=True` (Phase B / C Sleep):
              Pure top-down cascade (I_bot = 0 for all layers) + recurrent dynamics
              with `eff_fb_gain = fb_gain_b` and `i_bias_b`.
          - If `disable_bottom_up=False` (Phase A Wake / Inference):
              Full bidirectional closed loop with Stabilized Thalamic Gate at L1,
              RMS-scaled residual error circulation at L2..L, `eff_fb_gain = fb_gain`,
              and `i_bias`.
        """
        cfg = self.cfg
        L = self.n_layers
        H = cfg.n_hidden
        R = cfg.frame_repeat_steps
        B, n_frames = mask_f.shape
        T = n_frames * R
        dev, dt = mask_f.device, mask_f.dtype
        eff_fb_gain = cfg.fb_gain if fb_gain_override is None else float(fb_gain_override)

        m_seq_t = mask_f.repeat_interleave(R, dim=1).transpose(0, 1).contiguous()  # (T, B)
        valid_steps = m_seq_t.sum(dim=0, keepdim=True).t().clamp(min=1.0)         # (B, 1)

        x_aud_t = (
            (audio_features * cfg.input_scale).repeat_interleave(R, dim=1).transpose(0, 1).contiguous()
            if (audio_features is not None and not disable_bottom_up) else None
        )
        x_phn_t = (
            phoneme_onehot.repeat_interleave(R, dim=1).transpose(0, 1).contiguous()
            if phoneme_onehot is not None else None
        )
        w_ids_t = (
            word_ids.repeat_interleave(R, dim=1).transpose(0, 1).contiguous()
            if (word_ids is not None and cfg.vocab_size > 0) else None
        )

        # Effective transposed weight matrices & phase-appropriate intrinsic bias
        w_rec_t = [(layer.w_rec * layer.rec_mask).t() for layer in self.layers]
        w_bot_t = [layer.w_bottom.t() for layer in self.layers]
        w_fb_t = [
            layer.get_effective_w_fb().t() if layer.w_fb is not None else None
            for layer in self.layers
        ]
        w_skip_t = [
            (layer.w_skip * layer.skip_mask).t() if layer.w_skip is not None else None
            for layer in self.layers
        ]
        w_phn_t = [
            layer.w_phn_in.t() if layer.w_phn_in is not None else None
            for layer in self.layers
        ]
        active_i_bias = [
            (layer.i_bias_b if (disable_bottom_up and layer.i_bias_b is not None) else layer.i_bias)
            for layer in self.layers
        ]
        w_gate_l1_t = self.w_gate_l1.t() if self.w_gate_l1 is not None else None
        w_gate_top_t = self.w_gate_top.t() if self.w_gate_top is not None else None

        v = [torch.zeros((B, H), device=dev, dtype=dt) for _ in range(L)]
        a = [torch.zeros((B, H), device=dev, dtype=dt) for _ in range(L)]
        q = [torch.zeros((B, H), device=dev, dtype=dt) for _ in range(L)]
        zbb = [torch.zeros((B, H), device=dev, dtype=dt) for _ in range(L)]
        ref_c = [torch.zeros((B, H), device=dev, dtype=torch.int32) for _ in range(L)]
        spike_counts = [torch.zeros((B, H), device=dev, dtype=dt) for _ in range(L)]

        zeros_bh = torch.zeros((B, H), device=dev, dtype=dt)
        zeros_ref = torch.zeros((B, H), device=dev, dtype=torch.int32)
        zeros_in = torch.zeros((B, cfg.n_in), device=dev, dtype=dt)

        if save_for_eprop:
            psi_hist = [torch.empty((T, B, H), device=dev, dtype=dt) for _ in range(L)]
            b_hist = [torch.empty((T, B, H), device=dev, dtype=dt) for _ in range(L)]
            z_hist = [torch.empty((T, B, H), device=dev, dtype=dt) for _ in range(L)]
            zbb_hist = [torch.empty((T, B, H), device=dev, dtype=dt) for _ in range(L)]
            u_bot_hist = [
                torch.empty((T, B, cfg.n_in if k == 0 else H), device=dev, dtype=dt)
                for k in range(L)
            ]
            gate_hist = (
                torch.empty((T, B, cfg.n_in), device=dev, dtype=dt)
                if (cfg.use_thalamic_gate and x_aud_t is not None) else None
            )
        else:
            psi_hist = b_hist = z_hist = zbb_hist = u_bot_hist = []
            gate_hist = None
            zbb_frame_sum = [torch.zeros((B, n_frames, H), device=dev, dtype=dt) for _ in range(L)]

        use_err_circ = (not disable_bottom_up) and (cfg.err_beta > 0.0 and eff_fb_gain > 0.0)

        for s in range(T):
            act = m_seq_t[s].unsqueeze(-1) > 0.5
            f_idx = s // R

            # Step 1: Spike & double-exponential synaptic filter update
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

            # Step 2: Compute unified top-down predictions h_hat[k] = W_fb_eff[k] @ zbb[k+1]
            h_hat: List[Optional[torch.Tensor]] = [None for _ in range(L)]
            if eff_fb_gain > 0.0:
                for k in range(L - 1):
                    if w_fb_t[k] is not None:
                        h_hat[k] = torch.matmul(zbb_curr[k + 1], w_fb_t[k])

            # Step 3: Membrane & adaptation update across all layers
            for k in range(L):
                layer = self.layers[k]
                I_rec = torch.matmul(zbb_curr[k], w_rec_t[k])

                # Bottom-up drive (completely disabled in Phase B / C pure top-down mode)
                if disable_bottom_up:
                    u_bot_k = zeros_in if k == 0 else zeros_bh
                    I_bot = zeros_bh
                elif k == 0:
                    if x_aud_t is not None:
                        x_s = x_aud_t[s]
                        if cfg.use_thalamic_gate and w_gate_l1_t is not None and w_gate_top_t is not None:
                            g_logits = (
                                torch.matmul(zbb_curr[0], w_gate_l1_t)
                                + torch.matmul(zbb_curr[L - 1], w_gate_top_t)
                                + self.b_gate
                            )
                            g_s = 1.0 + 0.5 * torch.tanh(g_logits)
                            u_bot_k = g_s * x_s
                            if save_for_eprop and gate_hist is not None:
                                gate_hist[s] = g_s
                        else:
                            u_bot_k = x_s
                        I_bot = torch.matmul(u_bot_k, w_bot_t[0])
                    else:
                        u_bot_k = zeros_in
                        I_bot = zeros_bh
                else:
                    if use_err_circ and h_hat[k - 1] is not None:
                        z_prev_l = zbb_curr[k - 1]
                        ln_z = F.layer_norm(z_prev_l, (H,))
                        ln_p = F.layer_norm(h_hat[k - 1], (H,))
                        e_prev = ln_z - ln_p
                        rms_z = z_prev_l.pow(2).mean(dim=-1, keepdim=True).add(1e-8).sqrt()
                        u_bot_k = z_prev_l + cfg.err_beta * rms_z * torch.tanh(e_prev)
                    else:
                        u_bot_k = zbb_curr[k - 1]
                    I_bot = torch.matmul(u_bot_k, w_bot_t[k])

                if save_for_eprop:
                    u_bot_hist[k][s] = u_bot_k

                # Adjacent top-down feedback drive (scaled by active phase gain)
                I_fb = eff_fb_gain * h_hat[k] if h_hat[k] is not None else zeros_bh

                # Long-range skip feedback drive (top layer -> phoneme layer)
                if w_skip_t[k] is not None and layer.skip_gain > 0.0:
                    I_skip = layer.skip_gain * torch.matmul(zbb_curr[L - 1], w_skip_t[k])
                else:
                    I_skip = zeros_bh

                # Discrete phoneme clamp port
                if x_phn_t is not None and w_phn_t[k] is not None and layer.phn_in_gain > 0.0:
                    I_phn = layer.phn_in_gain * torch.matmul(x_phn_t[s], w_phn_t[k])
                else:
                    I_phn = zeros_bh

                # Discrete lexical clamp port (top layer, Stage 2)
                if w_ids_t is not None and layer.w_lex is not None and layer.lex_in_gain > 0.0:
                    valid_w = w_ids_t[s] >= 0
                    safe_ids = w_ids_t[s].clamp(min=0)
                    lex_vec = F.embedding(safe_ids, layer.w_lex)
                    I_lex = layer.lex_in_gain * torch.where(valid_w.unsqueeze(-1), lex_vec, zeros_bh)
                else:
                    I_lex = zeros_bh

                in_ref = ref_c[k] > 0
                fired_b = z_curr[k] > 0.5
                v_next = (
                    layer.alpha * v[k]
                    + I_bot + I_rec + I_fb + I_skip + I_phn + I_lex
                    + active_i_bias[k]
                    - z_curr[k] * b_curr[k]
                )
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
            "fb_gain_used": eff_fb_gain,
            "disable_bottom_up": disable_bottom_up,
            "m_seq_t": m_seq_t,
            "valid_steps": valid_steps,
            "spike_counts": spike_counts,
            "psi_hist": psi_hist,
            "b_hist": b_hist,
            "z_hist": z_hist,
            "zbb_hist": zbb_hist,
            "u_bot_hist": u_bot_hist,
            "gate_hist": gate_hist,
            "x_aud_t": x_aud_t,
            "x_phn_t": x_phn_t,
            "w_ids_t": w_ids_t,
        }


# =============================================================================
# 2. 局所損失 & 勾配計算関数群
# =============================================================================
def _multi_horizon_cpc_loss_and_grad(
    h_k: torch.Tensor,                                   # (B, T_f, H)
    tgt_k: torch.Tensor,                                 # (B, T_f, D_tgt)
    mask_f: torch.Tensor,                                # (B, T_f)
    lengths: torch.Tensor,                               # (B,)
    horizons: Tuple[int, ...],
    tau: float,
    neg_intra: int,
    neg_cross: int,
    guard: int,
    weight: float,
    train: bool,
    shared_lower_layer: Optional[BiCycleV2CorticalLayer] = None,
    detach_shared_w: bool = False,
    pred_heads: Optional[nn.ModuleList] = None,
) -> Tuple[float, float, torch.Tensor]:
    """
    Causal multi-horizon InfoNCE.
      - If `shared_lower_layer` is provided: uses `shared_lower_layer.get_effective_w_fb()`
        (Unified FB-CPC with unit row-L2 Weight Normalization).
        If `detach_shared_w=True`, W_fb is kept frozen during autograd (Phase A safety).
      - Otherwise: uses `pred_heads[h_idx]` per horizon (e.g. L1 fbank CPC).
    """
    B, T_f, _ = h_k.shape
    dev = h_k.device
    do_back = bool(train and weight > 0.0)
    h_leaf = h_k.detach().requires_grad_(do_back)
    tgt_norm = F.normalize(tgt_k.detach(), dim=-1, eps=1e-8)

    valid_mask = mask_f > 0.5
    flat_tgt = tgt_norm[valid_mask]
    n_total = int(flat_tgt.size(0))

    total_loss_sum = torch.tensor(0.0, device=dev)
    total_pairs = 0
    total_correct = 0

    shared_preds = None
    if shared_lower_layer is not None:
        w_eff = shared_lower_layer.get_effective_w_fb()
        assert w_eff is not None
        if detach_shared_w:
            w_eff = w_eff.detach()
        shared_preds = F.normalize(F.linear(h_leaf, w_eff), dim=-1, eps=1e-8)

    for h_idx, delta in enumerate(horizons):
        if shared_preds is not None:
            preds = shared_preds
        else:
            assert pred_heads is not None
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

    if do_back:
        loss_for_grad = (weight / (float(B) * float(len(horizons)))) * total_loss_sum
        loss_for_grad.backward()
        d_h = h_leaf.grad.detach() * mask_f.unsqueeze(-1)
    else:
        d_h = torch.zeros_like(h_k)

    return float(total_loss_sum.item()) / float(total_pairs), float(total_correct) / float(total_pairs), d_h


def _same_frame_align_loss_and_grad(
    h_src: torch.Tensor,            # (B, T_f, H)
    h_tgt: torch.Tensor,            # (B, T_f, D_tgt)
    mask_f: torch.Tensor,           # (B, T_f)
    lengths: torch.Tensor,          # (B,)
    proj_head: Optional[nn.Linear], # None -> identity (direct cosine alignment)
    tau: float,
    neg_intra: int,
    neg_cross: int,
    guard: int,
    weight: float,
    train: bool,
) -> Tuple[float, float, torch.Tensor]:
    """Same-frame InfoNCE aligning h_src(t) -> sg(h_tgt(t))."""
    B, T_f, _ = h_src.shape
    dev = h_src.device
    do_back = bool(train and weight > 0.0)
    h_leaf = h_src.detach().requires_grad_(do_back)
    src_proj = proj_head(h_leaf) if proj_head is not None else h_leaf
    preds = F.normalize(src_proj, dim=-1, eps=1e-8)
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

    if do_back:
        loss_for_grad = (weight / float(B)) * total_loss_sum
        loss_for_grad.backward()
        d_h = h_leaf.grad.detach() * mask_f.unsqueeze(-1)
    else:
        d_h = torch.zeros_like(h_src)

    return float(total_loss_sum.item()) / float(total_pairs), float(total_correct) / float(total_pairs), d_h


def _ntp_loss_and_grad(
    h_top: torch.Tensor,              # (B, T_f, H)
    next_word_ids: torch.Tensor,      # (B, T_f) long (-100 ignored)
    boundary_mask: torch.Tensor,      # (B, T_f) float
    ntp_head: nn.Linear,
    weight: float,
    train: bool,
) -> Tuple[float, float, torch.Tensor]:
    """L4 Next-Token Prediction CE at token boundary frames."""
    B, T_f, _ = h_top.shape
    eff_mask = (boundary_mask > 0.5) & (next_word_ids >= 0)
    n_tok = int(eff_mask.sum().item())
    if n_tok == 0:
        return 0.0, 0.0, torch.zeros_like(h_top)

    do_back = bool(train and weight > 0.0)
    h_leaf = h_top.detach().requires_grad_(do_back)
    logits = ntp_head(h_leaf)
    logits_sel = logits[eff_mask]
    tgts_sel = next_word_ids[eff_mask]

    ce_sum = F.cross_entropy(logits_sel, tgts_sel, reduction="sum")
    acc = float((logits_sel.argmax(dim=-1) == tgts_sel).float().mean().item())
    loss_val = float(ce_sum.item()) / float(n_tok)

    if do_back:
        ((weight / float(B)) * ce_sum).backward()
        d_h = h_leaf.grad.detach() * eff_mask.float().unsqueeze(-1)
    else:
        d_h = torch.zeros_like(h_top)
    return loss_val, acc, d_h


def _add_grad(param: Optional[nn.Parameter], g: Optional[torch.Tensor]) -> None:
    if param is None or g is None or (not param.requires_grad):
        return
    if param.grad is None:
        param.grad = g.clone()
    else:
        param.grad.add_(g)


@torch.no_grad()
def _accumulate_local_eprop_grads(
    model: BiCycleHCPv2Network,
    dyn: Dict[str, object],
    d_h_list: List[torch.Tensor],
    update_bot: bool = True,
    update_rec: bool = True,
    update_fb: bool = True,
    update_l1_gate: bool = True,
) -> None:
    """
    Computes exact layer-local e-prop gradients and ACCUMULATES them ONLY into
    the parameters owned by the active phase.
    When `cfg.intrinsic_plasticity=True`, synaptic weights receive pure task
    gradients (Mv_task) and L_reg routes exclusively to the active phase's
    learnable per-neuron bias (`i_bias_b` in Phase B/C, `i_bias` in Phase A).
    """
    cfg = model.cfg
    L = model.n_layers
    H = cfg.n_hidden
    m_seq_t: torch.Tensor = dyn["m_seq_t"]                # type: ignore
    valid_steps: torch.Tensor = dyn["valid_steps"]        # type: ignore
    spike_counts: List[torch.Tensor] = dyn["spike_counts"]  # type: ignore
    psi_hist: List[torch.Tensor] = dyn["psi_hist"]        # type: ignore
    b_hist: List[torch.Tensor] = dyn["b_hist"]            # type: ignore
    z_hist: List[torch.Tensor] = dyn["z_hist"]            # type: ignore
    zbb_hist: List[torch.Tensor] = dyn["zbb_hist"]        # type: ignore
    u_bot_hist: List[torch.Tensor] = dyn["u_bot_hist"]    # type: ignore
    gate_hist: Optional[torch.Tensor] = dyn["gate_hist"]  # type: ignore
    x_aud_t: Optional[torch.Tensor] = dyn["x_aud_t"]      # type: ignore
    x_phn_t: Optional[torch.Tensor] = dyn["x_phn_t"]      # type: ignore
    w_ids_t: Optional[torch.Tensor] = dyn["w_ids_t"]      # type: ignore
    disable_bot = bool(dyn.get("disable_bottom_up", False))
    sep_reg = bool(cfg.intrinsic_plasticity)

    T, B = m_seq_t.shape
    if T <= 1:
        return

    for k in range(L):
        layer = model.layers[k]
        fb_gain_used = float(dyn.get("fb_gain_used", layer.fb_gain))
        Mv, g_ibias = layer.compute_local_eprop_adjoint(
            d_h_frame=d_h_list[k],
            m_seq_t=m_seq_t,
            valid_steps=valid_steps,
            psi_hist=psi_hist[k],
            b_hist=b_hist[k],
            z_hist=z_hist[k],
            spike_count=spike_counts[k],
            repeat_steps=cfg.frame_repeat_steps,
            c_reg=cfg.c_reg,
            f_target=cfg.f_target_per_step,
            separate_reg=sep_reg,
        )
        Mv_shift = Mv[1:].reshape((T - 1) * B, H)

        # 0) Intrinsic Plasticity: route L_reg exclusively to active phase's per-neuron i_bias
        if sep_reg and g_ibias is not None:
            target_ibias = layer.i_bias_b if (disable_bot and layer.i_bias_b is not None) else layer.i_bias
            _add_grad(target_ibias, g_ibias)

        # 1) Recurrent weights (Phase B owned in strict Wake-Sleep; pure task grad)
        if update_rec:
            g_rec = torch.matmul(Mv_shift.t(), zbb_hist[k][:-1].reshape((T - 1) * B, H)) * layer.rec_mask
            _add_grad(layer.w_rec, g_rec)

        # 2) Bottom-up weights (Phase A owned; pure task grad)
        if update_bot and (not disable_bot) and (k > 0 or x_aud_t is not None):
            g_bot = torch.matmul(
                Mv_shift.t(), u_bot_hist[k][:-1].reshape((T - 1) * B, layer.n_bot)
            )
            _add_grad(layer.w_bottom, g_bot)

        # 3) Stabilized Thalamic Gate local gradients (Phase A owned; pure task grad)
        if (
            k == 0
            and update_l1_gate
            and (not disable_bot)
            and cfg.use_thalamic_gate
            and gate_hist is not None
            and x_aud_t is not None
            and model.w_gate_l1 is not None
        ):
            d_x_tilde = torch.matmul(Mv_shift, layer.w_bottom)  # ((T-1)*B, n_in)
            x_prev = x_aud_t[:-1].reshape((T - 1) * B, cfg.n_in)
            g_prev = gate_hist[:-1].reshape((T - 1) * B, cfg.n_in)
            dg_dlogit = 0.5 * (1.0 - 4.0 * (g_prev - 1.0).pow(2)).clamp(min=0.0)
            delta_g = d_x_tilde * x_prev * dg_dlogit

            z1_prev = zbb_hist[0][:-1].reshape((T - 1) * B, H)
            ztop_prev = zbb_hist[L - 1][:-1].reshape((T - 1) * B, H)
            _add_grad(model.w_gate_l1, torch.matmul(delta_g.t(), z1_prev))
            _add_grad(model.w_gate_top, torch.matmul(delta_g.t(), ztop_prev))
            _add_grad(model.b_gate, delta_g.sum(dim=0))

        # 4) Adjacent top-down feedback weights (Phase B owned; unit row-norm tangent Jacobian)
        if update_fb and layer.w_fb is not None and fb_gain_used > 0.0:
            g_fb_eff = fb_gain_used * torch.matmul(
                Mv_shift.t(), zbb_hist[k + 1][:-1].reshape((T - 1) * B, H)
            )
            if layer.fb_mask is not None:
                g_fb_eff = g_fb_eff * layer.fb_mask

            if layer.fb_weight_norm:
                w_masked = layer.w_fb * layer.fb_mask if layer.fb_mask is not None else layer.w_fb
                row_norm = w_masked.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                w_hat = w_masked / row_norm
                dot = (g_fb_eff * w_hat).sum(dim=-1, keepdim=True)
                g_fb = (g_fb_eff - dot * w_hat) / row_norm
                if layer.fb_mask is not None:
                    g_fb = g_fb * layer.fb_mask
            else:
                g_fb = g_fb_eff

            _add_grad(layer.w_fb, g_fb)

        # 5) Long-range skip feedback weights (Phase B owned)
        if update_fb and layer.w_skip is not None and layer.skip_gain > 0.0:
            g_skip = (
                layer.skip_gain
                * torch.matmul(Mv_shift.t(), zbb_hist[L - 1][:-1].reshape((T - 1) * B, H))
                * layer.skip_mask
            )
            _add_grad(layer.w_skip, g_skip)

        # 6) Discrete phoneme clamp weights (Phase B owned)
        if update_fb and layer.w_phn_in is not None and x_phn_t is not None and layer.phn_in_gain > 0.0:
            g_phn = layer.phn_in_gain * torch.matmul(
                Mv_shift.t(), x_phn_t[:-1].reshape((T - 1) * B, cfg.n_phonemes)
            )
            _add_grad(layer.w_phn_in, g_phn)

        # 7) Discrete lexical clamp weights (Phase B / C owned)
        if update_fb and layer.w_lex is not None and w_ids_t is not None and layer.lex_in_gain > 0.0:
            ids_prev = w_ids_t[:-1].reshape((T - 1) * B)
            valid_w = ids_prev >= 0
            if valid_w.any():
                g_lex = torch.zeros_like(layer.w_lex)
                g_lex.index_add_(0, ids_prev[valid_w], layer.lex_in_gain * Mv_shift[valid_w])
                _add_grad(layer.w_lex, g_lex)


def _step_and_remask(
    model: BiCycleHCPv2Network,
    optimizer: torch.optim.Optimizer,
    grad_clip: float,
) -> None:
    with torch.no_grad():
        for layer in model.layers:
            if layer.w_rec.grad is not None:
                layer.w_rec.grad.mul_(layer.rec_mask)
            if layer.w_fb is not None and layer.w_fb.grad is not None and layer.fb_mask is not None:
                layer.w_fb.grad.mul_(layer.fb_mask)
            if layer.w_skip is not None and layer.w_skip.grad is not None and layer.skip_mask is not None:
                layer.w_skip.grad.mul_(layer.skip_mask)

        trainable = [p for p in model.parameters() if p.grad is not None]
        if grad_clip > 0.0 and trainable:
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        optimizer.step()

        for layer in model.layers:
            layer.w_rec.mul_(layer.rec_mask)
            if layer.w_fb is not None and layer.fb_mask is not None:
                layer.w_fb.mul_(layer.fb_mask)
            if layer.w_skip is not None and layer.skip_mask is not None:
                layer.w_skip.mul_(layer.skip_mask)
            if layer.intrinsic_plasticity:
                layer.i_bias.clamp_(min=layer.i_bias_min, max=layer.i_bias_max)
                if layer.i_bias_b is not None:
                    layer.i_bias_b.clamp_(min=layer.i_bias_min, max=layer.i_bias_max)


def compute_a2b_align_weight(cfg: BiCycleHCPv2Config, epoch: int) -> float:
    """Gentle linear ramp for A->B alignment so Phase B forms structure first."""
    if cfg.lambda_align_a2b <= 0.0:
        return 0.0
    if cfg.align_a2b_warmup_epochs <= 0:
        return cfg.lambda_align_a2b
    ramp = min(1.0, float(epoch) / float(cfg.align_a2b_warmup_epochs + 1))
    return cfg.lambda_align_a2b * ramp


# =============================================================================
# 3. 1 バッチの厳密 Wake-Sleep 学習 (Phase B 純粋生成 + Phase A 認識)
# =============================================================================
def run_batch_bicycle_hcp_v2(
    model: BiCycleHCPv2Network,
    optimizer: Optional[torch.optim.Optimizer],
    features: torch.Tensor,
    mask_f: torch.Tensor,
    lengths: torch.Tensor,
    labels_61: torch.Tensor,
    phn61_to_39: torch.Tensor,
    device: torch.device,
    epoch: int = 1,
    word_ids: Optional[torch.Tensor] = None,
    next_word_ids: Optional[torch.Tensor] = None,
    word_boundary_mask: Optional[torch.Tensor] = None,
    train: bool = True,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    cfg = model.cfg
    L = model.n_layers
    B, T_f, _ = features.shape
    phn_idx = model.phn_layer_idx
    strict_ws = bool(cfg.strict_wake_sleep)

    feats_dev = features.to(device=device, dtype=torch.float32)
    mask_dev = mask_f.to(device=device, dtype=torch.float32)
    lens_dev = lengths.to(device=device, dtype=torch.long)
    lbl61_dev = labels_61.to(device=device, dtype=torch.long)
    lbl39_dev = phn61_to_39[lbl61_dev]
    phn_onehot = F.one_hot(lbl61_dev, num_classes=cfg.n_phonemes).float() * mask_dev.unsqueeze(-1)

    w_ids_dev = word_ids.to(device=device, dtype=torch.long) if word_ids is not None else None
    nw_ids_dev = next_word_ids.to(device=device, dtype=torch.long) if next_word_ids is not None else None
    wb_mask_dev = word_boundary_mask.to(device=device, dtype=torch.float32) if word_boundary_mask is not None else None

    if train and optimizer is not None:
        optimizer.zero_grad(set_to_none=True)

    # -------------------------------------------------------------------------
    # Pass 1: Phase B (Sleep / Pure Top-Down Generation; I_bot = 0, gain = fb_gain_b)
    # -------------------------------------------------------------------------
    dyn_b = None
    h_lang: Optional[List[torch.Tensor]] = None
    fr_b: List[float] = [0.0 for _ in range(L)]
    if cfg.use_phoneme_clamp:
        dyn_b = model.forward_dynamics(
            audio_features=None,
            phoneme_onehot=phn_onehot,
            word_ids=w_ids_dev,
            mask_f=mask_dev,
            save_for_eprop=train,
            fb_gain_override=cfg.fb_gain_b,
            disable_bottom_up=strict_ws,
        )
        h_lang = dyn_b["h_100"]  # type: ignore
        fr_b = dyn_b["fr_hz"]    # type: ignore

    # -------------------------------------------------------------------------
    # Pass 2: Phase A (Wake / Audio Recognition; full closed loop, gain = fb_gain)
    # -------------------------------------------------------------------------
    dyn_a = model.forward_dynamics(
        audio_features=feats_dev,
        phoneme_onehot=None,
        word_ids=None,
        mask_f=mask_dev,
        save_for_eprop=train,
        fb_gain_override=cfg.fb_gain,
        disable_bottom_up=False,
    )
    h_aud: List[torch.Tensor] = dyn_a["h_100"]  # type: ignore
    fr_a: List[float] = dyn_a["fr_hz"]          # type: ignore

    # -------------------------------------------------------------------------
    # Phase B Local Losses (Concept-Driven Anchor; owns W_fb, W_rec, W_phn, W_lex, i_bias_b)
    # -------------------------------------------------------------------------
    td_aud_loss_val = 0.0
    td_aud_acc_val = 0.0
    cpc_b_losses: List[float] = []
    cpc_b_accs: List[float] = []
    align_b2a_losses: List[float] = [0.0 for _ in range(L)]
    align_b2a_accs: List[float] = [0.0 for _ in range(L)]
    ntp_loss_val = 0.0
    ntp_acc_val = 0.0

    d_h_b: Optional[List[torch.Tensor]] = None
    if cfg.use_phoneme_clamp and h_lang is not None and dyn_b is not None:
        d_h_b = [torch.zeros_like(h_lang[k]) for k in range(L)]

        # 1) L1 Top-down acoustic grounding (Concept -> Acoustic spectrum)
        if cfg.lambda_td_aud > 0.0:
            td_l, td_a, dh_td = _same_frame_align_loss_and_grad(
                h_src=h_lang[0],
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

        # 2) L2..L Top-down Unified FB-CPC (propagates temporal concept structure downward)
        for k in range(1, L):
            if cfg.use_unified_fb_cpc:
                lk, ak, dhk = _multi_horizon_cpc_loss_and_grad(
                    h_k=h_lang[k],
                    tgt_k=h_lang[k - 1],
                    mask_f=mask_dev,
                    lengths=lens_dev,
                    horizons=cfg.cpc_horizons[k],
                    tau=cfg.cpc_temperature,
                    neg_intra=cfg.cpc_neg_intra,
                    neg_cross=cfg.cpc_neg_cross,
                    guard=cfg.cpc_neg_guard,
                    weight=cfg.lambda_cpc_b,
                    train=train,
                    shared_lower_layer=model.layers[k - 1],
                    detach_shared_w=False,
                )
            else:
                assert model.sep_cpc_heads is not None
                lk, ak, dhk = _multi_horizon_cpc_loss_and_grad(
                    h_k=h_lang[k],
                    tgt_k=h_lang[k - 1],
                    mask_f=mask_dev,
                    lengths=lens_dev,
                    horizons=cfg.cpc_horizons[k],
                    tau=cfg.cpc_temperature,
                    neg_intra=cfg.cpc_neg_intra,
                    neg_cross=cfg.cpc_neg_cross,
                    guard=cfg.cpc_neg_guard,
                    weight=cfg.lambda_cpc_b,
                    train=train,
                    pred_heads=model.sep_cpc_heads[k - 1],
                )
            cpc_b_losses.append(lk)
            cpc_b_accs.append(ak)
            d_h_b[k] = d_h_b[k] + dhk

        # 3) Optional B->A alignment (disabled by default in concept-driven mode)
        if cfg.lambda_align_b2a > 0.0:
            for k in range(L):
                proj_k = model.align_heads_b2a[k] if model.align_heads_b2a is not None else None
                al_l, al_a, dh_al = _same_frame_align_loss_and_grad(
                    h_src=h_lang[k],
                    h_tgt=h_aud[k],
                    mask_f=mask_dev,
                    lengths=lens_dev,
                    proj_head=proj_k,
                    tau=cfg.cpc_temperature,
                    neg_intra=cfg.cpc_neg_intra,
                    neg_cross=cfg.cpc_neg_cross,
                    guard=cfg.cpc_neg_guard,
                    weight=cfg.lambda_align_b2a,
                    train=train,
                )
                align_b2a_losses[k] = al_l
                align_b2a_accs[k] = al_a
                d_h_b[k] = d_h_b[k] + dh_al

        # 4) Stage 2: L4 Next-Token Prediction
        if (
            model.ntp_head is not None
            and cfg.lambda_ntp > 0.0
            and nw_ids_dev is not None
            and wb_mask_dev is not None
        ):
            ntp_l, ntp_a, dh_ntp = _ntp_loss_and_grad(
                h_top=h_lang[L - 1],
                next_word_ids=nw_ids_dev,
                boundary_mask=wb_mask_dev,
                ntp_head=model.ntp_head,
                weight=cfg.lambda_ntp,
                train=train,
            )
            ntp_loss_val = ntp_l
            ntp_acc_val = ntp_a
            d_h_b[L - 1] = d_h_b[L - 1] + dh_ntp

    # -------------------------------------------------------------------------
    # Phase A Local Losses (Wake / Recognition; owns W_bottom, Thalamic Gate, i_bias)
    # -------------------------------------------------------------------------
    d_h_a: List[torch.Tensor] = [torch.zeros_like(h_aud[k]) for k in range(L)]

    # 1) L1 Fbank CPC (continuous acoustic grounding)
    cpc_l1_loss, cpc_l1_acc, dh0 = _multi_horizon_cpc_loss_and_grad(
        h_k=h_aud[0],
        tgt_k=feats_dev,
        mask_f=mask_dev,
        lengths=lens_dev,
        horizons=cfg.cpc_horizons[0],
        tau=cfg.cpc_temperature,
        neg_intra=cfg.cpc_neg_intra,
        neg_cross=cfg.cpc_neg_cross,
        guard=cfg.cpc_neg_guard,
        weight=cfg.lambda_cpc_l1,
        train=train,
        pred_heads=model.l1_cpc_heads,
    )
    d_h_a[0] = d_h_a[0] + dh0

    # 2) Optional L2..L Auxiliary FB-CPC in Phase A (0.0 by default in strict Wake-Sleep)
    cpc_a_mid_losses: List[float] = []
    cpc_a_mid_accs: List[float] = []
    if cfg.lambda_cpc_a_mid > 0.0:
        for k in range(1, L):
            if cfg.use_unified_fb_cpc:
                lk, ak, dhk = _multi_horizon_cpc_loss_and_grad(
                    h_k=h_aud[k],
                    tgt_k=h_aud[k - 1],
                    mask_f=mask_dev,
                    lengths=lens_dev,
                    horizons=cfg.cpc_horizons[k],
                    tau=cfg.cpc_temperature,
                    neg_intra=cfg.cpc_neg_intra,
                    neg_cross=cfg.cpc_neg_cross,
                    guard=cfg.cpc_neg_guard,
                    weight=cfg.lambda_cpc_a_mid,
                    train=train,
                    shared_lower_layer=model.layers[k - 1],
                    detach_shared_w=strict_ws,
                )
            else:
                assert model.sep_cpc_heads is not None
                lk, ak, dhk = _multi_horizon_cpc_loss_and_grad(
                    h_k=h_aud[k],
                    tgt_k=h_aud[k - 1],
                    mask_f=mask_dev,
                    lengths=lens_dev,
                    horizons=cfg.cpc_horizons[k],
                    tau=cfg.cpc_temperature,
                    neg_intra=cfg.cpc_neg_intra,
                    neg_cross=cfg.cpc_neg_cross,
                    guard=cfg.cpc_neg_guard,
                    weight=cfg.lambda_cpc_a_mid,
                    train=train,
                    pred_heads=model.sep_cpc_heads[k - 1],
                )
            cpc_a_mid_losses.append(lk)
            cpc_a_mid_accs.append(ak)
            d_h_a[k] = d_h_a[k] + dhk

    # 3) A -> B Concept Alignment (primary objective for upper layers L2..L, gentle at L1)
    w_a2b = compute_a2b_align_weight(cfg, epoch)
    align_a2b_losses: List[float] = [0.0 for _ in range(L)]
    align_a2b_accs: List[float] = [0.0 for _ in range(L)]
    if cfg.use_phoneme_clamp and h_lang is not None and cfg.lambda_align_a2b > 0.0:
        for k in range(L):
            w_k = (w_a2b * cfg.align_l1_scale) if k == 0 else w_a2b
            proj_k = model.align_heads_a2b[k] if model.align_heads_a2b is not None else None
            al_l, al_a, dh_al = _same_frame_align_loss_and_grad(
                h_src=h_aud[k],
                h_tgt=h_lang[k],
                mask_f=mask_dev,
                lengths=lens_dev,
                proj_head=proj_k,
                tau=cfg.cpc_temperature,
                neg_intra=cfg.cpc_neg_intra,
                neg_cross=cfg.cpc_neg_cross,
                guard=cfg.cpc_neg_guard,
                weight=w_k,
                train=train,
            )
            align_a2b_losses[k] = al_l
            align_a2b_accs[k] = al_a
            if w_k > 0.0:
                d_h_a[k] = d_h_a[k] + dh_al

    # 4) Auxiliary phoneme CE at phn_layer_idx
    cls_loss_val = 0.0
    cls_acc39_val = 0.0
    valid_frames = float(mask_dev.sum().item())
    if cfg.lambda_cls > 0.0 and valid_frames > 0.0:
        h_phn_leaf = h_aud[phn_idx].detach().requires_grad_(train)
        logits_phn = model.phn_cls_head(h_phn_leaf)
        ce_per_frame = F.cross_entropy(
            logits_phn.reshape(-1, cfg.n_phonemes),
            lbl61_dev.reshape(-1),
            reduction="none",
        ).view(B, T_f) * mask_dev
        ce_sum = ce_per_frame.sum()
        cls_loss_val = float(ce_sum.item()) / valid_frames
        pred39 = phn61_to_39[logits_phn.argmax(dim=-1)]
        cls_acc39_val = float(((pred39 == lbl39_dev) & (mask_dev > 0.5)).sum().item()) / valid_frames
        if train:
            ((cfg.lambda_cls / float(B)) * ce_sum).backward()
            d_h_a[phn_idx] = d_h_a[phn_idx] + h_phn_leaf.grad.detach() * mask_dev.unsqueeze(-1)

    # -------------------------------------------------------------------------
    # Accumulate strictly local E-prop gradients with orthogonal ownership & step
    # -------------------------------------------------------------------------
    if train and optimizer is not None:
        if dyn_b is not None and d_h_b is not None:
            _accumulate_local_eprop_grads(
                model,
                dyn_b,
                d_h_b,
                update_bot=(not strict_ws),
                update_rec=True,
                update_fb=True,
                update_l1_gate=False,
            )
        _accumulate_local_eprop_grads(
            model,
            dyn_a,
            d_h_a,
            update_bot=True,
            update_rec=(not strict_ws),
            update_fb=(not strict_ws),
            update_l1_gate=True,
        )
        _step_and_remask(model, optimizer, grad_clip)

    cpc_b_loss_avg = float(np.mean(cpc_b_losses)) if cpc_b_losses else 0.0
    cpc_b_acc_avg = float(np.mean(cpc_b_accs)) if cpc_b_accs else 0.0
    cpc_a_mid_loss_avg = float(np.mean(cpc_a_mid_losses)) if cpc_a_mid_losses else 0.0
    cpc_a_mid_acc_avg = float(np.mean(cpc_a_mid_accs)) if cpc_a_mid_accs else 0.0
    upper_a2b_loss = float(np.mean(align_a2b_losses[1:])) if L > 1 else align_a2b_losses[0]
    upper_a2b_acc = float(np.mean(align_a2b_accs[1:])) if L > 1 else align_a2b_accs[0]
    ib_a_mean = float(np.mean([layer.i_bias.mean().item() for layer in model.layers]))
    ib_b_mean = float(np.mean([
        (layer.i_bias_b if layer.i_bias_b is not None else layer.i_bias).mean().item()
        for layer in model.layers
    ]))

    return {
        "cpc_b_loss": cpc_b_loss_avg,
        "cpc_b_acc": cpc_b_acc_avg,
        "td_aud_loss": td_aud_loss_val,
        "td_aud_acc": td_aud_acc_val,
        "cpc_l1_loss": cpc_l1_loss,
        "cpc_l1_acc": cpc_l1_acc,
        "cpc_a_mid_loss": cpc_a_mid_loss_avg,
        "cpc_a_mid_acc": cpc_a_mid_acc_avg,
        "align_a2b_loss": upper_a2b_loss,
        "align_a2b_acc": upper_a2b_acc,
        "align_a2b_l1_acc": align_a2b_accs[0],
        "align_a2b_w": w_a2b,
        "align_b2a_loss": float(np.mean(align_b2a_losses)),
        "cls_loss": cls_loss_val,
        "cls_acc39": cls_acc39_val,
        "ntp_loss": ntp_loss_val,
        "ntp_acc": ntp_acc_val,
        "ib_a_mean": ib_a_mean,
        "ib_b_mean": ib_b_mean,
        "fr_a_l1": fr_a[0],
        "fr_a_mid": fr_a[min(1, L - 1)],
        "fr_a_top": fr_a[L - 1],
        "fr_b_l1": fr_b[0],
        "fr_b_mid": fr_b[min(1, L - 1)],
        "fr_b_top": fr_b[L - 1],
    }


def run_batch_phase_c_text(
    model: BiCycleHCPv2Network,
    optimizer: Optional[torch.optim.Optimizer],
    word_ids: torch.Tensor,            # (B, T_f) long
    next_word_ids: torch.Tensor,       # (B, T_f) long
    word_boundary_mask: torch.Tensor,  # (B, T_f) float
    mask_f: torch.Tensor,              # (B, T_f) float
    lengths: torch.Tensor,             # (B,) long
    device: torch.device,
    phoneme_onehot: Optional[torch.Tensor] = None,
    train: bool = True,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """
    Phase C (Text-Only Local E-prop Training for Stage 2):
      Pure top-down Sleep phase without audio pairs (I_bot = 0, fb_gain_b, i_bias_b).
      Updates ONLY Phase-B-owned weights (W_fb, W_rec, W_lex, W_phn, W_skip, i_bias_b, ntp_head).
    """
    cfg = model.cfg
    L = model.n_layers
    strict_ws = bool(cfg.strict_wake_sleep)
    assert model.ntp_head is not None, "Phase C requires vocab_size > 0."

    mask_dev = mask_f.to(device=device, dtype=torch.float32)
    lens_dev = lengths.to(device=device, dtype=torch.long)
    w_ids_dev = word_ids.to(device=device, dtype=torch.long)
    nw_ids_dev = next_word_ids.to(device=device, dtype=torch.long)
    wb_mask_dev = word_boundary_mask.to(device=device, dtype=torch.float32)
    phn_dev = phoneme_onehot.to(device=device, dtype=torch.float32) if phoneme_onehot is not None else None

    if train and optimizer is not None:
        optimizer.zero_grad(set_to_none=True)

    dyn_c = model.forward_dynamics(
        audio_features=None,
        phoneme_onehot=phn_dev,
        word_ids=w_ids_dev,
        mask_f=mask_dev,
        save_for_eprop=train,
        fb_gain_override=cfg.fb_gain_b,
        disable_bottom_up=strict_ws,
    )
    h_c: List[torch.Tensor] = dyn_c["h_100"]  # type: ignore
    fr_c: List[float] = dyn_c["fr_hz"]        # type: ignore
    d_h_c: List[torch.Tensor] = [torch.zeros_like(h_c[k]) for k in range(L)]

    # 1) L4 Next-Token Prediction
    ntp_l, ntp_a, dh_ntp = _ntp_loss_and_grad(
        h_top=h_c[L - 1],
        next_word_ids=nw_ids_dev,
        boundary_mask=wb_mask_dev,
        ntp_head=model.ntp_head,
        weight=cfg.lambda_ntp,
        train=train,
    )
    d_h_c[L - 1] = d_h_c[L - 1] + dh_ntp

    # 2) Top-down Unified FB-CPC for upper layers (L2..LL)
    cpc_losses: List[float] = []
    if cfg.use_unified_fb_cpc and cfg.lambda_cpc_b > 0.0:
        for k in range(1, L):
            lk, _, dhk = _multi_horizon_cpc_loss_and_grad(
                h_k=h_c[k],
                tgt_k=h_c[k - 1],
                mask_f=mask_dev,
                lengths=lens_dev,
                horizons=cfg.cpc_horizons[k],
                tau=cfg.cpc_temperature,
                neg_intra=cfg.cpc_neg_intra,
                neg_cross=cfg.cpc_neg_cross,
                guard=cfg.cpc_neg_guard,
                weight=cfg.lambda_cpc_b,
                train=train,
                shared_lower_layer=model.layers[k - 1],
                detach_shared_w=False,
            )
            cpc_losses.append(lk)
            d_h_c[k] = d_h_c[k] + dhk

    if train and optimizer is not None:
        _accumulate_local_eprop_grads(
            model,
            dyn_c,
            d_h_c,
            update_bot=(not strict_ws),
            update_rec=True,
            update_fb=True,
            update_l1_gate=False,
        )
        _step_and_remask(model, optimizer, grad_clip)

    return {
        "ntp_loss": ntp_l,
        "ntp_acc": ntp_a,
        "td_cpc_loss": float(np.mean(cpc_losses)) if cpc_losses else 0.0,
        "fr_c_top": fr_c[L - 1],
    }


def run_epoch(
    model: BiCycleHCPv2Network,
    loader: DataLoader,
    optimizer: Optional[torch.optim.Optimizer],
    phn61_to_39: torch.Tensor,
    device: torch.device,
    epoch: int = 1,
    grad_clip: float = 1.0,
    log_every: int = 50,
) -> Dict[str, float]:
    is_train = optimizer is not None
    acc: Dict[str, float] = {}
    n_b = 0
    t0 = time.time()

    for b_idx, batch in enumerate(loader, start=1):
        res = run_batch_bicycle_hcp_v2(
            model=model,
            optimizer=optimizer,
            features=batch["features"],
            mask_f=batch["mask"],
            lengths=batch["input_lengths"],
            labels_61=batch["frame_labels_61"],
            phn61_to_39=phn61_to_39,
            device=device,
            epoch=epoch,
            word_ids=batch.get("word_ids", None),
            next_word_ids=batch.get("next_word_ids", None),
            word_boundary_mask=batch.get("word_boundary_mask", None),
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
                f"B[TD:{res['td_aud_loss']:.2f}({res['td_aud_acc']*100:.1f}%),CPC:{res['cpc_b_loss']:.2f}({res['cpc_b_acc']*100:.1f}%)] | "
                f"A[A2B:{res['align_a2b_loss']:.2f}({res['align_a2b_acc']*100:.1f}%),L1:{res['cpc_l1_acc']*100:.1f}%,Cls39:{res['cls_acc39']*100:.1f}%] | "
                f"FR_A({res['fr_a_l1']:.0f},{res['fr_a_mid']:.0f},{res['fr_a_top']:.0f}) "
                f"FR_B({res['fr_b_l1']:.0f},{res['fr_b_mid']:.0f},{res['fr_b_top']:.0f}) "
                f"iB(A:{res['ib_a_mean']:+.3f},B:{res['ib_b_mean']:+.3f})"
            )

    summary = {k: v / max(1, n_b) for k, v in acc.items()}
    summary["elapsed_sec"] = time.time() - t0
    return summary


def compute_scheduled_lr(base_lr: float, epoch: int, lr_decay_every: int, lr_decay: float) -> float:
    if lr_decay_every <= 0:
        return base_lr
    return base_lr * (lr_decay ** ((epoch - 1) // lr_decay_every))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Strict Wake-Sleep BiCycle-HCP v2.2 with Intrinsic Plasticity.")
    parser.add_argument("--timit_dir", type=str, required=True)
    parser.add_argument("--hpeprop_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--feature_type", type=str, default="fbank", choices=["fbank", "mfcc"])
    parser.add_argument("--n_layers", type=int, default=3)
    parser.add_argument("--n_hidden", type=int, default=512)
    parser.add_argument("--phoneme_layer_idx", type=int, default=-1, help="-1: auto (L-1 for 3L, L2 for 4L)")
    parser.add_argument("--vocab_size", type=int, default=0, help=">0 enables Stage-2 L4 lexical port & NTP")
    parser.add_argument("--tau_mem_min", type=float, default=10.0)
    parser.add_argument("--tau_mem_max", type=float, default=40.0)
    parser.add_argument("--tau_alif_min", type=float, default=100.0)
    parser.add_argument("--tau_alif_max", type=float, default=300.0)
    parser.add_argument("--tau_d_min", type=float, default=5.0)
    parser.add_argument("--tau_d_max", type=float, default=5.0)
    parser.add_argument(
        "--fb_gain_a", "--fb_gain", dest="fb_gain", type=float, default=0.3,
        help="Top-down feedback gain for Phase A (Wake) and inference.",
    )
    parser.add_argument(
        "--fb_gain_b", type=float, default=0.8,
        help="Top-down feedback gain for Phase B (Sleep) and Phase C (text-only).",
    )
    parser.add_argument("--skip_gain", type=float, default=0.0, help=">0 enables long-range skip FB (top->phn_layer)")
    parser.add_argument("--err_beta", type=float, default=0.2, help="RMS-scaled error circulation gain")
    parser.add_argument("--phn_in_gain", type=float, default=1.5)
    parser.add_argument("--lex_in_gain", type=float, default=1.5)
    parser.add_argument("--rec_sparsity", type=float, default=0.9)
    parser.add_argument("--fb_sparsity", type=float, default=0.0, help="v2.2 default: 0.0 (dense W_fb)")
    parser.add_argument("--use_thalamic_gate", action="store_true", default=True)
    parser.add_argument("--no_thalamic_gate", dest="use_thalamic_gate", action="store_false")
    parser.add_argument("--use_unified_fb_cpc", action="store_true", default=True)
    parser.add_argument("--no_unified_fb_cpc", dest="use_unified_fb_cpc", action="store_false")
    parser.add_argument("--fb_weight_norm", action="store_true", default=True)
    parser.add_argument("--no_fb_weight_norm", dest="fb_weight_norm", action="store_false")
    parser.add_argument("--strict_wake_sleep", action="store_true", default=True)
    parser.add_argument("--no_strict_wake_sleep", dest="strict_wake_sleep", action="store_false")
    parser.add_argument("--intrinsic_plasticity", action="store_true", default=True)
    parser.add_argument("--no_intrinsic_plasticity", dest="intrinsic_plasticity", action="store_false")
    parser.add_argument("--i_bias_min", type=float, default=-0.2)
    parser.add_argument("--i_bias_max", type=float, default=0.2)
    parser.add_argument("--align_use_proj", action="store_true", default=False)
    parser.add_argument("--no_phoneme_clamp", action="store_true")
    parser.add_argument("--c_reg", type=float, default=10.0)
    parser.add_argument("--f_target_hz", type=float, default=30.0)
    # Wake-Sleep loss weights
    parser.add_argument("--lambda_td_aud", type=float, default=1.0)
    parser.add_argument("--lambda_cpc_b", type=float, default=1.0)
    parser.add_argument("--lambda_cpc_l1", type=float, default=1.0)
    parser.add_argument("--lambda_cpc_a_mid", type=float, default=0.0)
    parser.add_argument("--lambda_cls", type=float, default=0.5)
    parser.add_argument("--lambda_align_a2b", type=float, default=1.0)
    parser.add_argument("--align_l1_scale", type=float, default=0.25)
    parser.add_argument("--align_a2b_warmup_epochs", type=int, default=2)
    parser.add_argument("--lambda_align_b2a", type=float, default=0.0)
    parser.add_argument("--lambda_ntp", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0005)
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
    n_phonemes = int(phn_meta["num_classes_61"])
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
        cfg = BiCycleHCPv2Config.from_dict(resume_ckpt["config"])
    else:
        cfg = BiCycleHCPv2Config(
            n_in=train_set.feature_dim,
            n_phonemes=n_phonemes,
            vocab_size=args.vocab_size,
            n_layers=args.n_layers,
            n_hidden=args.n_hidden,
            phoneme_layer_idx=args.phoneme_layer_idx,
            rec_sparsity=args.rec_sparsity,
            fb_sparsity=args.fb_sparsity,
            fb_gain=args.fb_gain,
            fb_gain_b=args.fb_gain_b,
            skip_gain=args.skip_gain,
            err_beta=args.err_beta,
            phn_in_gain=args.phn_in_gain,
            lex_in_gain=args.lex_in_gain,
            use_thalamic_gate=args.use_thalamic_gate,
            use_unified_fb_cpc=args.use_unified_fb_cpc,
            fb_weight_norm=args.fb_weight_norm,
            strict_wake_sleep=args.strict_wake_sleep,
            intrinsic_plasticity=args.intrinsic_plasticity,
            i_bias_min=args.i_bias_min,
            i_bias_max=args.i_bias_max,
            align_use_proj=args.align_use_proj,
            tau_mem_min=args.tau_mem_min,
            tau_mem_max=args.tau_mem_max,
            tau_alif_min=args.tau_alif_min,
            tau_alif_max=args.tau_alif_max,
            tau_d_min=args.tau_d_min,
            tau_d_max=args.tau_d_max,
            c_reg=args.c_reg,
            f_target_hz=args.f_target_hz,
            lambda_td_aud=args.lambda_td_aud,
            lambda_cpc_b=args.lambda_cpc_b,
            lambda_cpc_l1=args.lambda_cpc_l1,
            lambda_cpc_a_mid=args.lambda_cpc_a_mid,
            lambda_cls=args.lambda_cls,
            lambda_align_a2b=args.lambda_align_a2b,
            align_l1_scale=args.align_l1_scale,
            align_a2b_warmup_epochs=args.align_a2b_warmup_epochs,
            lambda_align_b2a=args.lambda_align_b2a,
            lambda_ntp=args.lambda_ntp,
            use_phoneme_clamp=(not args.no_phoneme_clamp),
        )

    model = BiCycleHCPv2Network(cfg).to(device)
    p_info = model.count_params()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        eps=1e-5,
        weight_decay=args.weight_decay,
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
            f"Initialized Strict Wake-Sleep BiCycle-HCP v2.2 {cfg.n_layers}L{cfg.n_hidden} on {device} | "
            f"encoder_nonzero={p_info['encoder_nonzero']:,} ({p_info['encoder_nonzero']/1e6:.2f}M) | "
            f"strict_ws={cfg.strict_wake_sleep}, IP={cfg.intrinsic_plasticity}([{cfg.i_bias_min},{cfg.i_bias_max}]), "
            f"fb_sp={cfg.fb_sparsity}, fb_gain=(A:{cfg.fb_gain},B:{cfg.fb_gain_b}), "
            f"wnorm={cfg.fb_weight_norm}(unit), err_beta={cfg.err_beta}(rms), gate={cfg.use_thalamic_gate}(tanh), "
            f"proj={cfg.align_use_proj}, lr={args.lr:.2e} | "
            f"B(td={cfg.lambda_td_aud},cpc={cfg.lambda_cpc_b},b2a={cfg.lambda_align_b2a}) "
            f"A(a2b={cfg.lambda_align_a2b}[l1x{cfg.align_l1_scale},w={cfg.align_a2b_warmup_epochs}],l1={cfg.lambda_cpc_l1},mid={cfg.lambda_cpc_a_mid},cls={cfg.lambda_cls}) | "
            f"tau_mem={[round(x,1) for x in cfg.tau_mems]}, tau_alif={[round(x,1) for x in cfg.tau_alifs]}, tau_d={[round(x,1) for x in cfg.tau_ds]}"
        )

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "task": "bicycle_hcp_v2_2_strict_wakesleep_intrinsic_plasticity",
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

        w_a2b_now = compute_a2b_align_weight(cfg, ep)
        print(f"\n--- Epoch {ep:02d}/{args.epochs:02d} (lr={lr_now:.2e}, a2b_w={w_a2b_now:.2f}) ---")
        tr = run_epoch(model, train_loader, optimizer, phn61_to_39, device, epoch=ep, grad_clip=args.grad_clip)
        dv = run_epoch(model, dev_loader, None, phn61_to_39, device, epoch=ep, grad_clip=args.grad_clip)

        # Constant selection metric combining Wake (A->B + L1 + Cls) and Sleep (TD + CPC_B)
        dev_score = (
            dv["align_a2b_loss"]
            + 0.5 * dv["cpc_l1_loss"]
            + 0.5 * dv["cls_loss"]
            + 0.5 * dv["td_aud_loss"]
            + 0.5 * dv["cpc_b_loss"]
            + 0.5 * dv["ntp_loss"]
        )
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
            f"Train B[TD:{tr['td_aud_acc']*100:.1f}%,CPC:{tr['cpc_b_acc']*100:.1f}%] "
            f"A[A2B:{tr['align_a2b_acc']*100:.1f}%,L1:{tr['cpc_l1_acc']*100:.1f}%,Cls39:{tr['cls_acc39']*100:.1f}%] | "
            f"Dev B[TD:{dv['td_aud_acc']*100:.1f}%,CPC:{dv['cpc_b_acc']*100:.1f}%] "
            f"A[A2B:{dv['align_a2b_acc']*100:.1f}%,L1:{dv['cpc_l1_acc']*100:.1f}%,Cls39:{dv['cls_acc39']*100:.1f}%] "
            f"(score={dev_score:.3f}, iB=A:{dv['ib_a_mean']:+.3f}/B:{dv['ib_b_mean']:+.3f}) {'[BEST]' if is_best else ''}"
        )

    print(f"\n[Done] Best checkpoint saved to: {os.path.join(args.save_dir, 'best_model.pt')} (best_score={best_score:.4f})")


if __name__ == "__main__":
    main()
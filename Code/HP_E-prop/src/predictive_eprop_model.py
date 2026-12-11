#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Predictive E-prop Model Implementation for TIMIT Comparison.

Based on:
  Davide Noe, Hideaki Yamamoto, Yuichi Katori, Shigeo Sato (2026),
  "Predictive E-prop: A biologically inspired approach to train predictive
  coding-based recurrent spiking neural networks" (bioRxiv 2026.02.12.705507),
  with exact double-exponential filtering of eligibility traces following
  Bellec et al. (2020), "A solution to the learning dilemma for recurrent
  networks of spiking neurons" (Supplementary Note 3).

Key equations implemented:
  - Eq. (1): v^{t+1} = alpha * v^t + xi * W_in d^t + W_rec z_bar_bar^t
                       + W_fb y^t + I_bias + s^t - z^t * b^t
  - Eq. (2): Double-exponential synaptic filter (q, z_bar_bar) with 1-step causal delay:
             z_bar_bar^t = kappa_d * z_bar_bar^{t-1} + q^{t-1}
             q^t         = kappa_r * q^{t-1} + (1 / (tau_r * tau_d)) * z^t
  - Exact e-prop gradient with double-exponential filtered eligibility trace:
             e_bar_bar^t = kappa_d * e_bar_bar^{t-1} + q_e^{t-1}
             q_e^t       = kappa_r * q_e^{t-1} + (1 / (tau_r * tau_d)) * e_trace^t
             dE/dW_rec   ~= sum_t (B d^t) * e_bar_bar^{t - delta}
             (When symmetric_eprop=True, uses B = W_out^T instead of random fixed B.)
  - Eq. (7)-(10): Tent surrogate gradient psi & ALIF/LIF eligibility trace e_{ij}^t
  - Eq. (11): Output weight update dE/dW_out = sum_t d^t (z_bar_bar^{t - delta})^T
  - Eq. (S1)-(S3): Firing-rate homeostatic regularization every t_delay ms & weight decay
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


def _parse_dtype(val: Any) -> torch.dtype:
    if isinstance(val, torch.dtype):
        return val
    if isinstance(val, str):
        name = val.replace("torch.", "")
        if hasattr(torch, name):
            return getattr(torch, name)
    return torch.float32


@dataclass
class PredictiveEPropConfig:
    """Predictive E-prop (単層比較ベースライン) のハイパーパラメータ管理用 dataclass"""

    # データセット設定 (dataset.py と共通)
    processed_timit_dir: str = "/home/keitaro-sunagawa/Master-Research/Code/HP_E-prop/data/processed/timit_v1"
    feature_type: str = "fbank"             # "mfcc" (39次元) または "fbank" (123次元)
    input_scale: float = 0.1                # HP E-prop と揃えるための入力スケール係数

    # ネットワーク構造 (論文 2.1: LIF + ALIF 単層 RSNN)
    n_in: int = 123                         # __post_init__ で自動設定
    n_rec: int = 1024                       # 再帰層ニューロン数 (HP E-prop 4x256=1024 と揃える場合は 1024)
    alif_ratio: float = 2.0 / 3.0           # 論文 Table SI: N_LIF=100, N_ALIF=200 (2/3)
    rec_sparsity: float = 0.90              # 論文 Table SI は 0.99、HP E-prop 比較時は 0.90 推奨
    input_gain: float = 123.0               # 論文の g: W_in, W_fb ~ N(0, 1) / sqrt(g)
    symmetric_eprop: bool = False           # True: Symmetric E-prop (B = W_out^T), False: ランダム固定 B

    # 時間・同一入力・不応期・更新間隔・先読み予測設定 [ms / frames]
    dt: float = 1.0
    frame_repeat_ms: float = 5.0            # TIMIT 評価用: 5ms 同一入力を継続
    pred_horizon_frames: int = 0            # 0: 論文通り同時刻参照 (delta=0), >0: 指定フレーム数先の因果的先読み
    t_delay_ms: float = 10.0                # 論文の t_delay (重み更新 & 発火率正則化ウィンドウ [ms])
    refractory_ms: float = 5.0              # 論文 2.1: 5ms 不応期

    # ニューロン・シナプス時定数 [ms]
    tau_mem: float = 20.0                   # 論文 Table SI: 20 ms
    tau_alif: float = 200.0                 # 音声タスク用 (論文正弦波は 2000 ms)
    tau_r: float = 2.0                      # HP E-prop 比較用 (論文正弦波は 50 ms)
    tau_d: float = 5.0                      # HP E-prop 比較用 (論文正弦波は 125 ms)

    # 閾値・適応強度・バイアス・疑似微分パラメータ
    v_th: float = 0.6                       # 論文 Table SI: 0.6
    beta_val: float = 0.07                  # ALIF 適応閾値係数
    i_bias: float = 0.02                    # 論文 Table SI: 0.02
    gamma_d: float = 0.3                    # 論文 Table SI: 0.3

    # Ornstein-Uhlenbeck ノイズ (論文 2.1: mu_s=0, tau_s=250ms; 0.0 で無効化)
    ou_mu: float = 0.0
    ou_sigma: float = 0.0
    ou_tau: float = 250.0

    # 正則化 (論文 Supplementary Eq. S1-S3)
    lambda_reg: float = 20.0                # 発火率正則化係数 (論文の lambda_reg)
    f_target_hz: float = 10.0               # 目標発火率 f* = 10 Hz (0.01 kHz)
    lambda_w: float = 5e-6                  # 重み減衰 (論文 Table SI: 5e-6)

    # 学習・最適化パラメータ
    batch_size: int = 8
    epochs: int = 20
    lr: float = 5e-4
    lr_decay_every: int = 0
    lr_decay: float = 0.5
    adam_eps: float = 1e-5
    grad_clip: float = 1.0
    use_adam: bool = True
    seed: int = 42

    # 保存設定
    save_dir: str = "./runs/predictive_eprop"
    save_every: int = 5
    resume: str = ""

    # 実行デバイス・データ型
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        if self.feature_type == "mfcc":
            self.n_in = 39
        elif self.feature_type == "fbank":
            self.n_in = 123
        else:
            raise ValueError(f"Unsupported feature_type: {self.feature_type}. Choose 'mfcc' or 'fbank'.")

        if self.n_rec < 1:
            raise ValueError(f"n_rec must be >= 1, got {self.n_rec}.")
        if not (0.0 <= self.rec_sparsity < 1.0):
            raise ValueError(f"rec_sparsity must be in [0.0, 1.0), got {self.rec_sparsity}.")
        if self.pred_horizon_frames < 0:
            raise ValueError(f"pred_horizon_frames must be >= 0, got {self.pred_horizon_frames}.")
        if self.input_gain <= 0.0:
            raise ValueError(f"input_gain must be > 0, got {self.input_gain}.")

        self.dtype = _parse_dtype(self.dtype)

    def to_serializable_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["dtype"] = str(self.dtype)
        d["pred_horizon_steps"] = self.pred_horizon_steps
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any], device: Optional[str] = None) -> "PredictiveEPropConfig":
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        if "dtype" in filtered:
            filtered["dtype"] = _parse_dtype(filtered["dtype"])
        if device is not None:
            filtered["device"] = device
        return cls(**filtered)

    @property
    def frame_repeat_steps(self) -> int:
        return max(1, int(round(self.frame_repeat_ms / self.dt)))

    @property
    def pred_horizon_steps(self) -> int:
        """出力 y^t が参照する z_bar_bar の遅延ステップ数 delta (0: 同時刻参照, >0: delta ステップ前参照)"""
        if self.pred_horizon_frames <= 0:
            return 0
        return self.pred_horizon_frames * self.frame_repeat_steps

    @property
    def update_interval_steps(self) -> Optional[int]:
        if self.t_delay_ms <= 0:
            return None
        return max(1, int(round(self.t_delay_ms / self.dt)))

    @property
    def refractory_steps(self) -> int:
        return max(0, int(round(self.refractory_ms / self.dt)))

    @property
    def f_target_per_step(self) -> float:
        return self.f_target_hz * (self.dt / 1000.0)

    @property
    def alpha(self) -> float:
        return math.exp(-self.dt / self.tau_mem)

    @property
    def rho(self) -> float:
        return math.exp(-self.dt / self.tau_alif)

    @property
    def decay_r(self) -> float:
        return math.exp(-self.dt / self.tau_r)

    @property
    def decay_d(self) -> float:
        return math.exp(-self.dt / self.tau_d)

    @property
    def syn_scale(self) -> float:
        return 1.0 / (self.tau_r * self.tau_d)


class PredictiveEPropNetwork(nn.Module):
    """
    単層 Predictive E-prop ネットワーク本体。
    - 固定重み: w_in (N_rec, N_in), w_fb (N_rec, N_in), B (N_rec, N_in)
    - 学習重み: w_rec (N_rec, N_rec), w_out (N_in, N_rec)
    """

    def __init__(self, cfg: PredictiveEPropConfig) -> None:
        super().__init__()
        self.cfg = cfg
        dev, dt = cfg.device, cfg.dtype
        n_in, n_rec = cfg.n_in, cfg.n_rec

        # ALIF / LIF マスク (beta_i)
        n_alif = int(round(n_rec * cfg.alif_ratio))
        beta_vec = torch.zeros(1, n_rec, device=dev, dtype=dt)
        if n_alif > 0:
            beta_vec[:, :n_alif] = cfg.beta_val
        self.register_buffer("beta", beta_vec)

        # スパース再帰マスク (対角0 + スパース率 rec_sparsity)
        rec_mask = self._create_rec_mask(n_rec, cfg.rec_sparsity, dev, dt)
        self.register_buffer("rec_mask", rec_mask)

        # 固定重み: W_in, W_fb ~ N(0, 1) / sqrt(g), Broadcast Alignment 行列 B
        in_scale = 1.0 / math.sqrt(cfg.input_gain)
        self.register_buffer("w_in", torch.randn(n_rec, n_in, device=dev, dtype=dt) * in_scale)
        self.register_buffer("w_fb", torch.randn(n_rec, n_in, device=dev, dtype=dt) * in_scale)
        self.register_buffer("B", torch.randn(n_rec, n_in, device=dev, dtype=dt) / math.sqrt(n_in))

        # 学習重み: W_rec, W_out ~ N(0, 1) / sqrt(N_rec)
        w_rec_init = (torch.randn(n_rec, n_rec, device=dev, dtype=dt) / math.sqrt(n_rec)) * rec_mask
        self.w_rec = nn.Parameter(w_rec_init)
        self.w_out = nn.Parameter(torch.randn(n_in, n_rec, device=dev, dtype=dt) / math.sqrt(n_rec))

        if cfg.use_adam:
            self.optimizer = torch.optim.Adam(
                self.parameters(),
                lr=cfg.lr,
                eps=cfg.adam_eps,
                weight_decay=cfg.lambda_w,
            )
        else:
            self.optimizer = torch.optim.SGD(
                self.parameters(),
                lr=cfg.lr,
                weight_decay=cfg.lambda_w,
            )

    @staticmethod
    def _create_rec_mask(n: int, sparsity: float, device: str, dtype: torch.dtype) -> torch.Tensor:
        diag_mask = 1.0 - torch.eye(n, device=device, dtype=dtype)
        if sparsity <= 0.0:
            return diag_mask
        keep_prob = 1.0 - sparsity
        sparse_mask = (torch.rand(n, n, device=device) < keep_prob).to(dtype)
        return sparse_mask * diag_mask

    @torch.no_grad()
    def forward_batch(
        self,
        features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        train: bool = True,
        xi: float = 1.0,
        return_spikes: bool = False,
        return_z_bar_bar: bool = False,
        return_a: bool = False,
        return_predictions: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        dataset.py の DataLoader 出力形式:
            features: (batch_size, num_frames, n_in)
            mask:     (batch_size, num_frames)  [1.0: 有効, 0.0: パディング]
        を受け取り、Predictive E-prop の順伝播・オンライン学習を実行する。
        - xi=1.0: Training / Error-Driven phase
        - xi=0.0: Free-running phase
        """
        cfg = self.cfg
        n_rec = cfg.n_rec
        repeat_steps = cfg.frame_repeat_steps
        update_steps = cfg.update_interval_steps
        delta = cfg.pred_horizon_steps  # 0: 同時刻参照 y^t = W_out z_bar_bar^t, >0: delta ステップ前参照

        if cfg.input_scale != 1.0:
            features = features * cfg.input_scale

        x_seq = features.repeat_interleave(repeat_steps, dim=1)
        batch_size, seq_len, n_in = x_seq.shape
        dev, dt = x_seq.device, x_seq.dtype

        if mask is not None:
            m_seq = mask.repeat_interleave(repeat_steps, dim=1)
        else:
            m_seq = torch.ones((batch_size, seq_len), device=dev, dtype=dt)

        valid_steps_per_sample = m_seq.sum(dim=1, keepdim=True).clamp(min=1.0)
        valid_steps = m_seq.sum().clamp(min=1.0).item()

        # ニューロン・シナプス状態の初期化
        v = torch.zeros((batch_size, n_rec), device=dev, dtype=dt)
        a = torch.zeros((batch_size, n_rec), device=dev, dtype=dt)
        b = torch.full((batch_size, n_rec), cfg.v_th, device=dev, dtype=dt)
        z = torch.zeros((batch_size, n_rec), device=dev, dtype=dt)
        psi = torch.zeros((batch_size, n_rec), device=dev, dtype=dt)
        psi_prev = torch.zeros((batch_size, n_rec), device=dev, dtype=dt)
        q = torch.zeros((batch_size, n_rec), device=dev, dtype=dt)
        z_bar_bar = torch.zeros((batch_size, n_rec), device=dev, dtype=dt)
        ref_count = torch.zeros((batch_size, n_rec), device=dev, dtype=torch.int32)

        # Ornstein-Uhlenbeck ノイズ状態
        use_ou = (cfg.ou_sigma > 0.0)
        s_ou = torch.full((batch_size, n_rec), cfg.ou_mu, device=dev, dtype=dt)
        ou_decay = cfg.dt / cfg.ou_tau
        ou_noise_std = cfg.ou_sigma * math.sqrt(2.0 * cfg.dt / cfg.ou_tau) if use_ou else 0.0

        # 適格性トレースおよび二重指数フィルタ済みトレース状態 (train=True 時のみ確保)
        if train:
            # LIF 成分: epsilon_{v, j}^t = alpha * epsilon_{v, j}^{t-1} + z_bar_bar_j^t
            eps_v_pre = torch.zeros((batch_size, n_rec), device=dev, dtype=dt)
            eps_v_pre_prev = torch.zeros((batch_size, n_rec), device=dev, dtype=dt)
            eps_v_pre_prev2 = torch.zeros((batch_size, n_rec), device=dev, dtype=dt)
            # ALIF 成分: epsilon_{b, ij}^t (B, N_rec, N_rec)
            eps_b = torch.zeros((batch_size, n_rec, n_rec), device=dev, dtype=dt)
            # 二重指数フィルタ済み適格性トレース: (q_e, e_bar_bar)
            q_e = torch.zeros((batch_size, n_rec, n_rec), device=dev, dtype=dt)
            e_bar_bar = torch.zeros((batch_size, n_rec, n_rec), device=dev, dtype=dt)
            # 発火率正則化用の生適格性トレース累積和 (E_reg は生スパイク z^t に直接依存)
            e_sum = torch.zeros((batch_size, n_rec, n_rec), device=dev, dtype=dt)

            grad_w_rec = torch.zeros_like(self.w_rec)
            grad_w_out = torch.zeros_like(self.w_out)

            # 遅延参照 (delta > 0) 用に e_bar_bar のリングバッファを保持
            if delta > 0:
                e_bar_bar_hist = torch.zeros((delta + 1, batch_size, n_rec, n_rec), device=dev, dtype=dt)
            else:
                e_bar_bar_hist = None
        else:
            eps_v_pre = eps_v_pre_prev = eps_v_pre_prev2 = None
            eps_b = q_e = e_bar_bar = e_sum = None
            grad_w_rec = grad_w_out = e_bar_bar_hist = None

        # z_bar_bar の遅延参照用リングバッファ (delta > 0 のみ使用)
        if delta > 0:
            z_hist_len = delta + 1
            z_bar_bar_hist = torch.zeros((z_hist_len, batch_size, n_rec), device=dev, dtype=dt)
            zeros_rec = torch.zeros((batch_size, n_rec), device=dev, dtype=dt)
        else:
            z_hist_len = 0
            z_bar_bar_hist = None
            zeros_rec = None

        # 統計・出力バッファ
        total_loss_e0 = 0.0
        total_loss_reg = 0.0
        reg_window_count = 0

        spike_counts = torch.zeros((batch_size, n_rec), device=dev, dtype=dt)
        win_spikes = torch.zeros((batch_size, n_rec), device=dev, dtype=dt)
        win_valid_steps = torch.zeros((batch_size, 1), device=dev, dtype=dt)

        spikes_out = torch.empty((batch_size, seq_len, n_rec), device=dev, dtype=dt) if return_spikes else None
        z_bar_bar_out = torch.empty((batch_size, seq_len, n_rec), device=dev, dtype=dt) if return_z_bar_bar else None
        a_out = torch.empty((batch_size, seq_len, n_rec), device=dev, dtype=dt) if return_a else None
        pred_out = torch.empty((batch_size, seq_len, n_in), device=dev, dtype=dt) if return_predictions else None

        alpha = cfg.alpha
        rho = cfg.rho
        decay_r = cfg.decay_r
        decay_d = cfg.decay_d
        syn_scale = cfg.syn_scale
        f_target = cfg.f_target_per_step
        beta_u = self.beta.unsqueeze(-1)  # (1, N_rec, 1)

        w_rec_eff = self.w_rec * self.rec_mask

        for t in range(seq_len):
            x_t = x_seq[:, t, :]
            m_t = m_seq[:, t : t + 1]  # (B, 1)

            # 1. 適応閾値 b^t・発火 z^t・疑似微分 psi^t・ダブル指数フィルタ z_bar_bar^t (Eq. 2, 7)
            # 更新順序: q^{t-1} を用いて z_bar_bar^t を更新 -> z^t を用いて q^t を更新 (1ステップ因果遅延)
            psi_prev.copy_(psi)
            b = cfg.v_th + self.beta * a
            in_ref = ref_count > 0

            fired = (v >= b) & (~in_ref)
            z = fired.to(dt)

            diff = torch.abs(v - b) / cfg.v_th
            psi_raw = (cfg.gamma_d / cfg.v_th) * torch.clamp(1.0 - diff, min=0.0)
            psi = torch.where(in_ref, torch.zeros_like(psi_raw), psi_raw)

            z_bar_bar.mul_(decay_d).add_(q)
            q.mul_(decay_r).add_(z, alpha=syn_scale)

            spike_counts.add_(z * m_t)
            win_spikes.add_(z * m_t)
            win_valid_steps.add_(m_t)

            if spikes_out is not None:
                spikes_out[:, t, :] = z
            if z_bar_bar_out is not None:
                z_bar_bar_out[:, t, :] = z_bar_bar

            # 予測出力に用いる z_bar_bar^{t - delta} を取得
            if delta == 0:
                z_for_pred = z_bar_bar
            else:
                assert z_bar_bar_hist is not None and zeros_rec is not None
                z_bar_bar_hist[t % z_hist_len].copy_(z_bar_bar)
                z_for_pred = z_bar_bar_hist[(t - delta) % z_hist_len] if t >= delta else zeros_rec

            # 2. 予測出力 y^t と予測誤差 d^t = y^t - x^t (Eq. 1, 4)
            y_t = torch.matmul(z_for_pred, self.w_out.t())
            d_t = (y_t - x_t) * m_t
            total_loss_e0 += 0.5 * d_t.pow(2).sum().item()
            if pred_out is not None:
                pred_out[:, t, :] = y_t

            # 3. 適格性トレース更新・二重指数フィルタ適用 & 勾配蓄積
            if train:
                assert (
                    eps_v_pre is not None
                    and eps_v_pre_prev is not None
                    and eps_v_pre_prev2 is not None
                    and eps_b is not None
                    and q_e is not None
                    and e_bar_bar is not None
                    and e_sum is not None
                    and grad_w_rec is not None
                    and grad_w_out is not None
                )
                eps_v_pre_prev2.copy_(eps_v_pre_prev)
                eps_v_pre_prev.copy_(eps_v_pre)
                eps_v_pre.mul_(alpha).add_(z_bar_bar)

                # Eq. (9): eps_b^t = psi^{t-1} * z_bar^{t-2} + (rho - beta * psi^{t-1}) * eps_b^{t-1}
                psi_p_u = psi_prev.unsqueeze(-1)  # (B, N_rec, 1)
                eps_b.mul_(rho - beta_u * psi_p_u).add_(psi_p_u * eps_v_pre_prev2.unsqueeze(1))

                # Eq. (10): e_{ij}^t = psi_i^t * (z_bar_j^{t-1} - beta_i * eps_{b, ij}^t)
                e_trace = psi.unsqueeze(-1) * (eps_v_pre_prev.unsqueeze(1) - beta_u * eps_b)
                e_sum.add_(e_trace * m_t.unsqueeze(-1))

                # 二重指数フィルタ済み適格性トレース e_bar_bar^t (z_bar_bar と同一の更新順序で 1ステップ遅延を整合)
                # e_bar_bar^t = kappa_d * e_bar_bar^{t-1} + q_e^{t-1}
                # q_e^t       = kappa_r * q_e^{t-1} + (1 / (tau_r * tau_d)) * e_trace^t
                e_bar_bar.mul_(decay_d).add_(q_e)
                q_e.mul_(decay_r).add_(e_trace, alpha=syn_scale)

                # 学習シグナル誤差因子 L_tilde_i^t
                # - symmetric_eprop=True : B = W_out^T (Symmetric E-prop)
                # - symmetric_eprop=False: ランダム固定行列 B (Broadcast Alignment)
                if cfg.symmetric_eprop:
                    L_t = torch.matmul(d_t, self.w_out)
                else:
                    L_t = torch.matmul(d_t, self.B.t())

                # 再帰重み勾配: dE/dW_rec ~= sum_t L_tilde^t * e_bar_bar^{t - delta}
                if delta == 0:
                    grad_w_rec.add_(torch.einsum("bi,bij->ij", L_t, e_bar_bar))
                else:
                    assert e_bar_bar_hist is not None
                    e_bar_bar_hist[t % (delta + 1)].copy_(e_bar_bar)
                    if t >= delta:
                        grad_w_rec.add_(
                            torch.einsum("bi,bij->ij", L_t, e_bar_bar_hist[(t - delta) % (delta + 1)])
                        )

                # Eq. (11): dE/dW_out = sum_t (y^t - x^t) (z_bar_bar^{t - delta})^T
                grad_w_out.add_(torch.einsum("bi,bj->ij", d_t, z_for_pred))

            # 4. 膜電位 v^{t+1}, 不応期, 適応変数 a^{t+1}, OU ノイズの更新 (Eq. 1)
            I_rec = torch.matmul(z_bar_bar, w_rec_eff.t())
            I_fb = torch.matmul(y_t, self.w_fb.t())
            v_next = alpha * v + I_rec + I_fb + cfg.i_bias - z * b
            if xi != 0.0:
                I_in = torch.matmul(d_t, self.w_in.t())
                v_next = v_next + xi * I_in
            if use_ou:
                s_ou = s_ou + (cfg.ou_mu - s_ou) * ou_decay + ou_noise_std * torch.randn_like(s_ou)
                v_next = v_next + s_ou

            v = torch.where(in_ref, v, v_next)

            ref_dec = torch.clamp(ref_count - 1, min=0)
            ref_count = torch.where(
                fired,
                torch.full_like(ref_count, cfg.refractory_steps),
                ref_dec,
            )
            a.mul_(rho).add_(z)
            if a_out is not None:
                a_out[:, t, :] = a

            # 5. t_delay ごと (または最終ステップ) に発火率正則化 & 重み更新 (Eq. S1-S3)
            is_update_step = (
                (update_steps is not None and (t + 1) % update_steps == 0)
                or (t == seq_len - 1)
            )
            if is_update_step:
                win_active = (win_valid_steps > 0).to(dt)  # (B, 1)
                num_active = win_active.sum().item()

                if num_active > 0:
                    win_denom = win_valid_steps.clamp(min=1.0)
                    f_av_win = win_spikes / win_denom
                    reg_sample = 0.5 * (f_av_win - f_target).pow(2).sum(dim=-1, keepdim=True)
                    total_loss_reg += (reg_sample * win_active).sum().item() / num_active
                    reg_window_count += 1

                    if train:
                        assert grad_w_rec is not None and grad_w_out is not None and e_sum is not None
                        if cfg.lambda_reg > 0.0:
                            L_reg = (cfg.lambda_reg * (f_av_win - f_target) / win_denom) * win_active
                            grad_w_rec.add_(torch.einsum("bi,bij->ij", L_reg, e_sum))

                        self.optimizer.zero_grad()
                        self.w_rec.grad = (grad_w_rec / num_active) * self.rec_mask
                        self.w_out.grad = grad_w_out / num_active

                        if cfg.grad_clip > 0.0:
                            torch.nn.utils.clip_grad_norm_(self.parameters(), cfg.grad_clip)

                        self.optimizer.step()
                        self.w_rec.mul_(self.rec_mask)
                        w_rec_eff = self.w_rec * self.rec_mask

                if train:
                    assert grad_w_rec is not None and grad_w_out is not None and e_sum is not None
                    grad_w_rec.zero_()
                    grad_w_out.zero_()
                    e_sum.zero_()

                win_spikes.zero_()
                win_valid_steps.zero_()

        f_av = spike_counts / valid_steps_per_sample
        result: Dict[str, torch.Tensor] = {
            "loss_e0": torch.tensor(total_loss_e0 / valid_steps),
            "loss_reg": torch.tensor(total_loss_reg / max(1, reg_window_count)),
            "fr_hz": torch.tensor(f_av.mean().item() * (1000.0 / cfg.dt)),
        }
        if spikes_out is not None:
            result["spikes"] = spikes_out
        if z_bar_bar_out is not None:
            result["z_bar_bar"] = z_bar_bar_out
        if a_out is not None:
            result["a"] = a_out
        if pred_out is not None:
            result["predictions"] = pred_out

        return result
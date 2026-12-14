#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Core Model Definitions for Multi-layer Hierarchical Predictive E-prop (HP E-prop).

Variable names follow the mathematical notation in draft_MasterResearch.tex:
  - Membrane potential: v, adaptation variable: a, adaptive threshold: b
  - Spikes: z, surrogate derivative: psi
  - Double-exponential filter state & output: q, z_bar_bar
  - Eligibility vector & trace: epsilon_v, epsilon_a, e_trace
  - Double-filtered eligibility trace: q_e, e_bar_bar
  - Weights: w_rec (W^rec), w_bottom (W^bottom), w_top (W^top), B_{k} (B)

Prediction timing convention:
  - Layer 1 (k=0): causal future prediction with horizon delta = pred_horizon_steps
      e^{(0), t} = x^t - W^{top, (0)} z_bar_bar^{(1), t - delta}
  - Higher layers (k>=1): same-timestep hierarchical predictive coding (no extra 1-step shift)
      e^{(k), t} = z_bar_bar^{(k), t} - W^{top, (k)} z_bar_bar^{(k+1), t}

Causal Masked Predictive Coding (optional, active only when train=True):
  - Time & frequency masking applied to sensory input during Stage-1 training,
    while the prediction target remains the clean unmasked x^t (phonemic restoration).
  - Can be configured via HPEPropConfig fields or environment variables:
      HP_MASK_TIME_PROB, HP_MASK_TIME_LEN, HP_MASK_FREQ_PROB, HP_MASK_FREQ_WIDTH, HP_MASK_MODE

Contains:
  - HPEPropConfig
  - EligibilityTrace2D
  - HPEPropLayer
  - HPEPropNetwork
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn


def _geomspace(start: float, stop: float, num: int) -> Tuple[float, ...]:
    if num <= 1:
        return (float(start),)
    ratio = (stop / start) ** (1.0 / (num - 1))
    return tuple(float(start * (ratio ** i)) for i in range(num))


def _linspace(start: float, stop: float, num: int) -> Tuple[float, ...]:
    if num <= 1:
        return (float(start),)
    step = (stop - start) / (num - 1)
    return tuple(float(start + step * i) for i in range(num))


def _parse_dtype(val: Any) -> torch.dtype:
    if isinstance(val, torch.dtype):
        return val
    if isinstance(val, str):
        name = val.replace("torch.", "")
        if hasattr(torch, name):
            return getattr(torch, name)
    return torch.float32


@dataclass
class HPEPropConfig:
    """多層 HP E-prop (Hierarchical Predictive E-prop) のハイパーパラメータ管理用 dataclass"""

    # データセット設定 (preprocess_timit.py / dataset.py の出力形式に対応)
    processed_timit_dir: str = "/home/keitaro-sunagawa/Master-Research/Code/HP_E-prop/data/processed/timit_v1"
    feature_type: str = "fbank"             # "mfcc" (39次元) または "fbank" (123次元)
    input_scale: float = 1.0                # 入力特徴量へ掛けるスケール係数 (forward_batch 内で一貫適用)

    # ネットワーク構造 (入力次元, 層数, 各層ニューロン数)
    n_in: int = 123                         # __post_init__ で feature_type に合わせて自動設定
    n_layers: int = 4                       # 皮質層数 L (例: 2, 3, 4, 6, 8)
    n_hidden: int = 256                     # layer_sizes 未指定時の各層ニューロン数
    layer_sizes: Optional[Tuple[int, ...]] = None  # 層ごとのニューロン数を個別指定する場合
    alif_ratio_min: float = 0.5             # 第1層の ALIF 比率
    alif_ratio_max: float = 0.8             # 最上位層の ALIF 比率
    rec_sparsity: float = 0.9               # 再帰結合のスパース率 (0.9 = 90%を0にマスク)
    symmetric_eprop: bool = False           # True: Symmetric E-prop (B_k = W^{top, k}^T), False: ランダム固定 B_k
    freeze_w_bottom: bool = False           # True: w_bottom を初期ランダム重みで固定 (w_rec, w_top のみ学習)
    w_top_init_scale: float = 1.0           # w_top の初期化スケール (0.0 でゼロ初期化し初期ランダム予測ノイズを防止)
    direct_w_top: bool = False              # True: w_top を直接予測誤差勾配 (-e^{(k)} z_bar_bar^T) のみで更新

    # 因果的 Masked Predictive Coding (Stage-1 学習時のみ有効; None の場合は環境変数を参照し未設定なら無効)
    mask_time_prob: Optional[float] = None  # 時間マスク目標割合 (例: 0.20 = 約20%のフレームをマスク)
    mask_time_len: Optional[int] = None     # 時間マスクの最大連続フレーム長 (例: 4 = 2..4フレーム連続マスク)
    mask_freq_prob: Optional[float] = None  # 周波数マスク適用確率/発話 (例: 0.50 = 50%の発話に帯域マスク)
    mask_freq_width: Optional[int] = None   # 周波数マスク最大帯域幅 (基本帯域数; FBANK41ch中 例: 8)
    mask_mode: Optional[str] = None         # "precision" (精度重み0で誤差遮断) または "zero_input" (入力0置換)

    # 時間・同一入力・不応期・更新間隔・先読み予測設定 [ms / frames]
    dt: float = 1.0
    frame_repeat_ms: float = 5.0            # E-prop にならい 5ms 同一入力を継続
    pred_horizon_frames: int = 0            # 0: 従来通り 1 step 先予測, >0: 指定フレーム数先の因果的先読み予測
    update_interval_ms: Optional[float] = 10.0  # None: frame_repeat_ms ごと, >0: 指定msごと, <=0: バッチ末尾
    refractory_ms: float = 5.0              # 不応期の長さ [ms] (Predictive E-prop にならい 5ms)

    # ニューロン膜時定数・適応閾値時定数 [ms] (低次→高次へ対数等間隔で時間階層性を形成)
    tau_mem_min: float = 10.0
    tau_mem_max: float = 40.0
    tau_alif_min: float = 100.0
    tau_alif_max: float = 300.0

    # 閾値・適応強度・バイアス・疑似微分パラメータ
    v_th: float = 0.6
    beta_val: float = 0.07
    i_bias: float = 0.02
    gamma_d: float = 0.3

    # シナプス平滑化用 因果的ダブル指数フィルタ時定数 [ms]
    # tau_r_min/max, tau_d_min/max が未指定 (None) の場合は全層 tau_r, tau_d で均一設定
    tau_r: float = 2.0
    tau_d: float = 5.0
    tau_r_min: Optional[float] = None
    tau_r_max: Optional[float] = None
    tau_d_min: Optional[float] = None
    tau_d_max: Optional[float] = None

    # 発火率正則化 (E-prop Supplementary Note 2)
    c_reg: float = 20.0                     # 正則化強度係数 (0.0 で無効化)
    f_target_hz: float = 10.0               # 目標発火率 [Hz]

    # 学習・最適化パラメータ
    batch_size: int = 8
    epochs: int = 20
    lr: float = 5e-4
    lr_decay_every: int = 0                 # >0 で指定エポックごとに lr *= lr_decay (0 で無効)
    lr_decay: float = 0.5
    adam_eps: float = 1e-5                  # E-prop TIMIT にならい 1e-5
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    use_adam: bool = True
    seed: int = 42

    # チェックポイント・ログ保存設定
    save_dir: str = "./runs/hp_eprop"
    save_every: int = 5                     # 指定エポックごとに epoch_XX.pt を保存 (0 で無効)
    resume: str = ""                        # 学習を再開するチェックポイントパス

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

        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}.")

        if self.pred_horizon_frames < 0:
            raise ValueError(f"pred_horizon_frames must be >= 0, got {self.pred_horizon_frames}.")

        if self.w_top_init_scale < 0.0:
            raise ValueError(f"w_top_init_scale must be >= 0.0, got {self.w_top_init_scale}.")

        # 因果的 Masked Predictive Coding パラメータ解決 (未指定時は環境変数→デフォルト0.0)
        if self.mask_time_prob is None:
            self.mask_time_prob = float(os.environ.get("HP_MASK_TIME_PROB", "0.0"))
        else:
            self.mask_time_prob = float(self.mask_time_prob)

        if self.mask_time_len is None:
            self.mask_time_len = int(os.environ.get("HP_MASK_TIME_LEN", "4"))
        else:
            self.mask_time_len = int(self.mask_time_len)

        if self.mask_freq_prob is None:
            self.mask_freq_prob = float(os.environ.get("HP_MASK_FREQ_PROB", "0.0"))
        else:
            self.mask_freq_prob = float(self.mask_freq_prob)

        if self.mask_freq_width is None:
            self.mask_freq_width = int(os.environ.get("HP_MASK_FREQ_WIDTH", "8"))
        else:
            self.mask_freq_width = int(self.mask_freq_width)

        if self.mask_mode is None:
            self.mask_mode = os.environ.get("HP_MASK_MODE", "precision")
        else:
            self.mask_mode = str(self.mask_mode)

        if not (0.0 <= self.mask_time_prob < 1.0):
            raise ValueError(f"mask_time_prob must be in [0.0, 1.0), got {self.mask_time_prob}.")
        if self.mask_time_len < 1:
            raise ValueError(f"mask_time_len must be >= 1, got {self.mask_time_len}.")
        if not (0.0 <= self.mask_freq_prob <= 1.0):
            raise ValueError(f"mask_freq_prob must be in [0.0, 1.0], got {self.mask_freq_prob}.")
        if self.mask_freq_width < 0:
            raise ValueError(f"mask_freq_width must be >= 0, got {self.mask_freq_width}.")
        if self.mask_mode not in ("precision", "zero_input"):
            raise ValueError(f"Unsupported mask_mode: {self.mask_mode}. Choose 'precision' or 'zero_input'.")

        # シナプス時定数 tau_r, tau_d の層別設定解決 (後方互換維持)
        if self.tau_r_min is None and self.tau_r_max is None:
            self.tau_r_min = float(self.tau_r)
            self.tau_r_max = float(self.tau_r)
        elif self.tau_r_min is None:
            self.tau_r_min = float(self.tau_r)
            self.tau_r_max = float(self.tau_r_max)
        elif self.tau_r_max is None:
            self.tau_r_min = float(self.tau_r_min)
            self.tau_r_max = float(self.tau_r_min)
        else:
            self.tau_r_min = float(self.tau_r_min)
            self.tau_r_max = float(self.tau_r_max)
        self.tau_r = float(self.tau_r_min)

        if self.tau_d_min is None and self.tau_d_max is None:
            self.tau_d_min = float(self.tau_d)
            self.tau_d_max = float(self.tau_d)
        elif self.tau_d_min is None:
            self.tau_d_min = float(self.tau_d)
            self.tau_d_max = float(self.tau_d_max)
        elif self.tau_d_max is None:
            self.tau_d_min = float(self.tau_d_min)
            self.tau_d_max = float(self.tau_d_min)
        else:
            self.tau_d_min = float(self.tau_d_min)
            self.tau_d_max = float(self.tau_d_max)
        self.tau_d = float(self.tau_d_min)

        if self.tau_r_min <= 0.0 or self.tau_r_max <= 0.0:
            raise ValueError(f"tau_r_min/max must be > 0, got ({self.tau_r_min}, {self.tau_r_max}).")
        if self.tau_d_min <= 0.0 or self.tau_d_max <= 0.0:
            raise ValueError(f"tau_d_min/max must be > 0, got ({self.tau_d_min}, {self.tau_d_max}).")

        if self.layer_sizes is not None:
            self.layer_sizes = tuple(int(x) for x in self.layer_sizes)
            if len(self.layer_sizes) != self.n_layers:
                raise ValueError(
                    f"len(layer_sizes) ({len(self.layer_sizes)}) must match n_layers ({self.n_layers})."
                )
        else:
            self.layer_sizes = tuple([self.n_hidden] * self.n_layers)

        if not (0.0 <= self.rec_sparsity < 1.0):
            raise ValueError(f"rec_sparsity must be in [0.0, 1.0), got {self.rec_sparsity}.")

        self.dtype = _parse_dtype(self.dtype)

    def to_serializable_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["dtype"] = str(self.dtype)
        d["tau_mems"] = list(self.tau_mems)
        d["tau_alifs"] = list(self.tau_alifs)
        d["tau_rs"] = list(self.tau_rs)
        d["tau_ds"] = list(self.tau_ds)
        d["alif_ratios"] = list(self.alif_ratios)
        d["pred_horizon_steps"] = self.pred_horizon_steps
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any], device: Optional[str] = None) -> "HPEPropConfig":
        """チェックポイントや config.json の辞書から HPEPropConfig を安全に復元する"""
        valid_keys = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        if "dtype" in filtered:
            filtered["dtype"] = _parse_dtype(filtered["dtype"])
        if "layer_sizes" in filtered and filtered["layer_sizes"] is not None:
            filtered["layer_sizes"] = tuple(int(x) for x in filtered["layer_sizes"])
        if device is not None:
            filtered["device"] = device
        return cls(**filtered)

    @property
    def use_causal_mask(self) -> bool:
        return (
            (self.mask_time_prob is not None and self.mask_time_prob > 0.0)
            or (
                self.mask_freq_prob is not None
                and self.mask_freq_prob > 0.0
                and self.mask_freq_width is not None
                and self.mask_freq_width > 0
            )
        )

    @property
    def frame_repeat_steps(self) -> int:
        return max(1, int(round(self.frame_repeat_ms / self.dt)))

    @property
    def pred_horizon_steps(self) -> int:
        """第1層の先読み予測ステップ数 Delta (0フレーム指定時は従来の 1 ステップ先予測)"""
        if self.pred_horizon_frames <= 0:
            return 1
        return self.pred_horizon_frames * self.frame_repeat_steps

    @property
    def update_interval_steps(self) -> Optional[int]:
        """None の場合はバッチ末尾更新、正の整数の場合はそのステップ数ごとに更新"""
        if self.update_interval_ms is None:
            return self.frame_repeat_steps
        if self.update_interval_ms <= 0:
            return None
        return max(1, int(round(self.update_interval_ms / self.dt)))

    @property
    def refractory_steps(self) -> int:
        return max(0, int(round(self.refractory_ms / self.dt)))

    @property
    def f_target_per_step(self) -> float:
        return self.f_target_hz * (self.dt / 1000.0)

    @property
    def tau_mems(self) -> Tuple[float, ...]:
        return _geomspace(self.tau_mem_min, self.tau_mem_max, self.n_layers)

    @property
    def tau_alifs(self) -> Tuple[float, ...]:
        return _geomspace(self.tau_alif_min, self.tau_alif_max, self.n_layers)

    @property
    def tau_rs(self) -> Tuple[float, ...]:
        assert self.tau_r_min is not None and self.tau_r_max is not None
        return _geomspace(self.tau_r_min, self.tau_r_max, self.n_layers)

    @property
    def tau_ds(self) -> Tuple[float, ...]:
        assert self.tau_d_min is not None and self.tau_d_max is not None
        return _geomspace(self.tau_d_min, self.tau_d_max, self.n_layers)

    @property
    def alif_ratios(self) -> Tuple[float, ...]:
        return _linspace(self.alif_ratio_min, self.alif_ratio_max, self.n_layers)

    @property
    def alphas(self) -> Tuple[float, ...]:
        return tuple(math.exp(-self.dt / tau) for tau in self.tau_mems)

    @property
    def rhos(self) -> Tuple[float, ...]:
        return tuple(math.exp(-self.dt / tau) for tau in self.tau_alifs)

    @property
    def decay_rs(self) -> Tuple[float, ...]:
        return tuple(math.exp(-self.dt / tau) for tau in self.tau_rs)

    @property
    def decay_ds(self) -> Tuple[float, ...]:
        return tuple(math.exp(-self.dt / tau) for tau in self.tau_ds)

    @property
    def syn_scales(self) -> Tuple[float, ...]:
        return tuple(1.0 / (tr * td) for tr, td in zip(self.tau_rs, self.tau_ds))

    @property
    def decay_r(self) -> float:
        return self.decay_rs[0]

    @property
    def decay_d(self) -> float:
        return self.decay_ds[0]

    @property
    def syn_scale(self) -> float:
        return self.syn_scales[0]


class EligibilityTrace2D:
    """
    ALIF / LIF 統一の適格性ベクトル (epsilon_v, epsilon_a)、適格性トレース e_trace、
    二重指数フィルタ済みトレース e_bar_bar、および発火率正則化用のサンプル別累積トレース e_sum を
    GPU 上で保持・更新するクラス。
    形状: (batch_size, n_post, n_pre)
    """

    def __init__(
        self,
        batch_size: int,
        n_post: int,
        n_pre: int,
        cfg: HPEPropConfig,
        decay_r: float,
        decay_d: float,
        syn_scale: float,
    ) -> None:
        shape = (batch_size, n_post, n_pre)
        dev, dt = cfg.device, cfg.dtype
        self.epsilon_v = torch.zeros(shape, device=dev, dtype=dt)
        self.epsilon_a = torch.zeros(shape, device=dev, dtype=dt)
        self.q_e = torch.zeros(shape, device=dev, dtype=dt)
        self.e_bar_bar = torch.zeros(shape, device=dev, dtype=dt)
        self.e_sum = torch.zeros(shape, device=dev, dtype=dt)

        self.decay_r = decay_r
        self.decay_d = decay_d
        self.syn_scale = syn_scale

    @torch.no_grad()
    def update(
        self,
        alpha: float,
        rho: float,
        beta: torch.Tensor,         # (1, n_post)
        psi_prev: torch.Tensor,     # (B, n_post)
        psi_curr: torch.Tensor,     # (B, n_post)
        b_prev: torch.Tensor,       # (B, n_post)
        z_prev: torch.Tensor,       # (B, n_post)
        pre_input: torch.Tensor,    # (B, n_pre)
        mask_t: Optional[torch.Tensor] = None,  # (B, 1)
    ) -> torch.Tensor:
        """TeX 仕様に基づく適格性ベクトル・適格性トレース・二重指数フィルタの更新"""
        beta_u = beta.unsqueeze(-1)
        psi_p = psi_prev.unsqueeze(-1)
        psi_c = psi_curr.unsqueeze(-1)
        b_p = b_prev.unsqueeze(-1)
        z_p = z_prev.unsqueeze(-1)
        pre_u = pre_input.unsqueeze(1)  # (B, 1, n_pre)

        # ヤコビアン dh^t / dh^{t-1} の各成分 (式 (1) のリセット項 -z^{t-1} b^{t-1} に厳密整合)
        j_vv = alpha - b_p * psi_p
        j_va = beta_u * (psi_p * b_p - z_p)
        j_av = psi_p
        j_aa = rho - beta_u * psi_p

        new_epsilon_v = j_vv * self.epsilon_v + j_va * self.epsilon_a + pre_u
        new_epsilon_a = j_av * self.epsilon_v + j_aa * self.epsilon_a
        self.epsilon_v.copy_(new_epsilon_v)
        self.epsilon_a.copy_(new_epsilon_a)

        e_trace = psi_c * (self.epsilon_v - beta_u * self.epsilon_a)

        if mask_t is not None:
            self.e_sum.add_(e_trace * mask_t.unsqueeze(-1))
        else:
            self.e_sum.add_(e_trace)

        self.e_bar_bar.mul_(self.decay_d).add_(self.q_e)
        self.q_e.mul_(self.decay_r).add_(e_trace, alpha=self.syn_scale)

        return self.e_bar_bar


class HPEPropLayer:
    """HP E-prop の単一皮質層 (ALIF + LIF 混在ニューロン群) の状態と動態を管理するクラス"""

    def __init__(
        self,
        n_neurons: int,
        alif_ratio: float,
        alpha: float,
        rho: float,
        beta_val: float,
        I_bias: float,
        decay_r: float,
        decay_d: float,
        syn_scale: float,
        cfg: HPEPropConfig,
    ) -> None:
        self.n = n_neurons
        self.alpha = alpha
        self.rho = rho
        self.I_bias = I_bias
        self.v_th = cfg.v_th
        self.gamma_d = cfg.gamma_d
        self.refractory_steps = cfg.refractory_steps
        self.decay_r = decay_r
        self.decay_d = decay_d
        self.syn_scale = syn_scale
        self.device = cfg.device
        self.dtype = cfg.dtype

        n_alif = int(round(n_neurons * alif_ratio))
        beta_vec = torch.zeros(1, n_neurons, device=self.device, dtype=self.dtype)
        if n_alif > 0:
            beta_vec[:, :n_alif] = beta_val
        self.beta = beta_vec

        self.v: torch.Tensor
        self.a: torch.Tensor
        self.b: torch.Tensor
        self.z: torch.Tensor
        self.psi: torch.Tensor
        self.q: torch.Tensor
        self.z_bar_bar: torch.Tensor
        self.z_bar_bar_prev: torch.Tensor
        self.ref_count: torch.Tensor

        self.psi_prev: torch.Tensor
        self.b_prev: torch.Tensor
        self.z_prev: torch.Tensor

    @torch.no_grad()
    def reset_state(self, batch_size: int) -> None:
        shape = (batch_size, self.n)
        dev, dt = self.device, self.dtype
        self.v = torch.zeros(shape, device=dev, dtype=dt)
        self.a = torch.zeros(shape, device=dev, dtype=dt)
        self.b = torch.full(shape, self.v_th, device=dev, dtype=dt)
        self.z = torch.zeros(shape, device=dev, dtype=dt)
        self.psi = torch.zeros(shape, device=dev, dtype=dt)
        self.q = torch.zeros(shape, device=dev, dtype=dt)
        self.z_bar_bar = torch.zeros(shape, device=dev, dtype=dt)
        self.z_bar_bar_prev = torch.zeros(shape, device=dev, dtype=dt)
        self.ref_count = torch.zeros(shape, device=dev, dtype=torch.int32)

        self.psi_prev = torch.zeros(shape, device=dev, dtype=dt)
        self.b_prev = torch.full(shape, self.v_th, device=dev, dtype=dt)
        self.z_prev = torch.zeros(shape, device=dev, dtype=dt)

    @torch.no_grad()
    def compute_spike_and_surrogate(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """現在時刻 t の発火 z^t・疑似微分 psi^t・二重指数フィルタ済みスパイク z_bar_bar^t を計算する"""
        self.psi_prev.copy_(self.psi)
        self.b_prev.copy_(self.b)
        self.z_prev.copy_(self.z)
        self.z_bar_bar_prev.copy_(self.z_bar_bar)

        self.b = self.v_th + self.beta * self.a
        in_ref = self.ref_count > 0

        fired = (self.v >= self.b) & (~in_ref)
        self.z = fired.to(self.dtype)

        diff = torch.abs(self.v - self.b) / self.v_th
        psi_raw = (self.gamma_d / self.v_th) * torch.clamp(1.0 - diff, min=0.0)
        self.psi = torch.where(in_ref, torch.zeros_like(psi_raw), psi_raw)

        self.z_bar_bar.mul_(self.decay_d).add_(self.q)
        self.q.mul_(self.decay_r).add_(self.z, alpha=self.syn_scale)

        return self.z, self.z_bar_bar

    @torch.no_grad()
    def update_membrane_and_adaptation(
        self,
        e_self: Optional[torch.Tensor],
        I_bottom: torch.Tensor,
        I_rec: torch.Tensor,
    ) -> None:
        """
        時刻 t -> t+1 への膜電位 v と適応変数 a の更新 (式 (1), (6))。
        Predictive E-prop に従い、発火ステップで式 (1) の減算リセット (-z^t * b^t) を行い、
        不応期中 (ref_count > 0) はリセット後の膜電位に固定する。
        """
        in_ref = self.ref_count > 0
        fired = self.z > 0.5

        v_next = self.alpha * self.v + I_bottom + I_rec + self.I_bias - self.z * self.b
        if e_self is not None:
            v_next = v_next - e_self

        self.v = torch.where(in_ref, self.v, v_next)

        ref_dec = torch.clamp(self.ref_count - 1, min=0)
        self.ref_count = torch.where(
            fired,
            torch.full_like(self.ref_count, self.refractory_steps),
            ref_dec,
        )

        self.a.mul_(self.rho).add_(self.z)


class HPEPropNetwork(nn.Module):
    """
    任意層数 L の階層的予測符号化 SNN (HP E-prop) ネットワーク本体。
    - 層インデックス k = 0, ..., L-1 が論文の皮質層 l = 1, ..., L に対応。
    - 入力層 (l=0) の次元は n_in、各皮質層の次元は cfg.layer_sizes[k]。
    """

    def __init__(self, cfg: HPEPropConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_layers = cfg.n_layers
        assert cfg.layer_sizes is not None
        self.layer_sizes: Tuple[int, ...] = cfg.layer_sizes
        self.dims: Tuple[int, ...] = (cfg.n_in,) + self.layer_sizes

        dev, dt = cfg.device, cfg.dtype
        alphas = cfg.alphas
        rhos = cfg.rhos
        alif_ratios = cfg.alif_ratios
        decay_rs = cfg.decay_rs
        decay_ds = cfg.decay_ds
        syn_scales = cfg.syn_scales

        self.layers: List[HPEPropLayer] = [
            HPEPropLayer(
                n_neurons=self.layer_sizes[k],
                alif_ratio=alif_ratios[k],
                alpha=alphas[k],
                rho=rhos[k],
                beta_val=cfg.beta_val,
                I_bias=cfg.i_bias,
                decay_r=decay_rs[k],
                decay_d=decay_ds[k],
                syn_scale=syn_scales[k],
                cfg=cfg,
            )
            for k in range(self.n_layers)
        ]

        self.w_rec = nn.ParameterList()
        self.w_bottom = nn.ParameterList()
        self.w_top = nn.ParameterList()

        for k in range(self.n_layers):
            n_lower = self.dims[k]
            n_curr = self.dims[k + 1]

            rec_mask = self._create_rec_mask(n_curr, cfg.rec_sparsity, dev, dt)
            self.register_buffer(f"rec_mask_{k}", rec_mask)

            self.w_rec.append(nn.Parameter(self._init_rec_weight(n_curr, rec_mask, dev, dt)))
            self.w_bottom.append(
                nn.Parameter(
                    torch.randn(n_curr, n_lower, device=dev, dtype=dt) / math.sqrt(n_lower),
                    requires_grad=(not cfg.freeze_w_bottom),
                )
            )
            if cfg.w_top_init_scale == 0.0:
                w_top_init = torch.zeros(n_lower, n_curr, device=dev, dtype=dt)
            else:
                w_top_init = (
                    torch.randn(n_lower, n_curr, device=dev, dtype=dt) / math.sqrt(n_curr)
                ) * cfg.w_top_init_scale
            self.w_top.append(nn.Parameter(w_top_init))
            self.register_buffer(
                f"B_{k}",
                torch.randn(n_curr, n_lower, device=dev, dtype=dt) / math.sqrt(n_lower),
            )

        trainable_params = [p for p in self.parameters() if p.requires_grad]
        if cfg.use_adam:
            self.optimizer = torch.optim.Adam(
                trainable_params,
                lr=cfg.lr,
                eps=cfg.adam_eps,
                weight_decay=cfg.weight_decay,
            )
        else:
            self.optimizer = torch.optim.SGD(
                trainable_params,
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
            )

        self.et_rec: List[EligibilityTrace2D] = []
        self.et_bottom: List[Optional[EligibilityTrace2D]] = []
        self.et_top_self: List[Optional[EligibilityTrace2D]] = []
        self.et_top_upper: List[Optional[EligibilityTrace2D]] = []
        self.e_prev: List[torch.Tensor] = []

        if cfg.use_causal_mask:
            print(
                f"[Causal Mask Enabled] mode={cfg.mask_mode} | "
                f"time_prob={cfg.mask_time_prob:.2f} (max_len={cfg.mask_time_len}f) | "
                f"freq_prob={cfg.mask_freq_prob:.2f} (max_width={cfg.mask_freq_width}ch)"
            )

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ):
        """旧チェックポイントの 'w_bot.*' キーを自動で 'w_bottom.*' へ変換して読み込む"""
        remapped = {
            (k.replace("w_bot.", "w_bottom.", 1) if k.startswith("w_bot.") else k): v
            for k, v in state_dict.items()
        }
        return super().load_state_dict(remapped, strict=strict, assign=assign)

    def get_rec_mask(self, k: int) -> torch.Tensor:
        return getattr(self, f"rec_mask_{k}")

    def get_B(self, k: int) -> torch.Tensor:
        """
        学習シグナル逆投影行列 B^{(k)} (shape: n_curr, n_lower) を返す。
        - symmetric_eprop=True : B^{(k)} = (W^{top, (k)})^T (Symmetric E-prop)
        - symmetric_eprop=False: ランダム固定行列 B_k (Broadcast Alignment)
        """
        if self.cfg.symmetric_eprop:
            return self.w_top[k].t()
        return getattr(self, f"B_{k}")

    @staticmethod
    def _create_rec_mask(n: int, sparsity: float, device: str, dtype: torch.dtype) -> torch.Tensor:
        """対角成分を 0 とし、非対角成分を確率 (1 - sparsity) で 1 とする固定スパースマスクを生成"""
        diag_mask = 1.0 - torch.eye(n, device=device, dtype=dtype)
        if sparsity <= 0.0:
            return diag_mask
        keep_prob = 1.0 - sparsity
        sparse_mask = (torch.rand(n, n, device=device) < keep_prob).to(dtype)
        return sparse_mask * diag_mask

    @staticmethod
    def _init_rec_weight(n: int, rec_mask: torch.Tensor, device: str, dtype: torch.dtype) -> torch.Tensor:
        w = torch.randn(n, n, device=device, dtype=dtype) / math.sqrt(n)
        w.mul_(rec_mask)
        return w

    @torch.no_grad()
    def _sample_causal_keep_mask(
        self,
        batch_size: int,
        num_frames: int,
        n_in: int,
        frame_mask: Optional[torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        フレーム単位の因果的感覚マスク (keep_mask: 1.0=可視, 0.0=マスク) を生成する。
        - 時間マスク: 各発話の有効フレームに対して、連続 2..mask_time_len フレームの欠損スパンを配置
        - 周波数マスク: 静的+delta+delta-delta (n_in//3 単位) で同一周波数帯域を揃えてマスク
        """
        cfg = self.cfg
        keep = torch.ones((batch_size, num_frames, n_in), device=device, dtype=dtype)

        time_prob = cfg.mask_time_prob or 0.0
        time_max_len = cfg.mask_time_len or 4
        freq_prob = cfg.mask_freq_prob or 0.0
        freq_max_width = cfg.mask_freq_width or 0

        if frame_mask is not None:
            valid_lens = frame_mask.sum(dim=1).to(torch.int64).tolist()
        else:
            valid_lens = [num_frames] * batch_size

        # 1. 時間スパンマスク (発話ごとにランダム配置)
        if time_prob > 0.0 and num_frames > 1:
            min_len = min(2, time_max_len)
            avg_len = 0.5 * (min_len + time_max_len)
            for b in range(batch_size):
                T_valid = int(valid_lens[b])
                if T_valid <= 2:
                    continue
                n_spans = max(1, int(round((T_valid * time_prob) / max(1.0, avg_len))))
                for _ in range(n_spans):
                    span_len = int(torch.randint(min_len, time_max_len + 1, (1,)).item())
                    span_len = min(span_len, T_valid - 1)
                    # 先頭フレーム(t=0)は初期駆動のため残し、1..T_valid-span_len から開始
                    max_start = max(1, T_valid - span_len)
                    start = int(torch.randint(1, max_start + 1, (1,)).item())
                    keep[b, start : start + span_len, :] = 0.0

        # 2. 周波数帯域マスク (static / delta / delta-delta を同一周波数帯で連動マスク)
        if freq_prob > 0.0 and freq_max_width > 0:
            has_triplets = (n_in % 3 == 0)
            n_base = (n_in // 3) if has_triplets else n_in
            max_w = min(freq_max_width, n_base - 1)
            if max_w >= 1:
                for b in range(batch_size):
                    if float(torch.rand(1).item()) < freq_prob:
                        w = int(torch.randint(1, max_w + 1, (1,)).item())
                        f0 = int(torch.randint(0, n_base - w + 1, (1,)).item())
                        if has_triplets:
                            keep[b, :, f0 : f0 + w] = 0.0
                            keep[b, :, n_base + f0 : n_base + f0 + w] = 0.0
                            keep[b, :, 2 * n_base + f0 : 2 * n_base + f0 + w] = 0.0
                        else:
                            keep[b, :, f0 : f0 + w] = 0.0

        return keep

    @torch.no_grad()
    def reset_state(self, batch_size: int, allocate_traces: bool = True) -> None:
        cfg = self.cfg
        for layer in self.layers:
            layer.reset_state(batch_size)

        self.et_rec = []
        self.et_bottom = []
        self.et_top_self = []
        self.et_top_upper = []
        self.e_prev = []

        alloc_bot = allocate_traces and (not cfg.freeze_w_bottom)
        alloc_indirect_top = allocate_traces and (not cfg.direct_w_top)
        decay_rs = cfg.decay_rs
        decay_ds = cfg.decay_ds
        syn_scales = cfg.syn_scales

        for k in range(self.n_layers):
            n_lower = self.dims[k]
            n_curr = self.dims[k + 1]
            if allocate_traces:
                self.et_rec.append(
                    EligibilityTrace2D(
                        batch_size, n_curr, n_curr, cfg,
                        decay_r=decay_rs[k], decay_d=decay_ds[k], syn_scale=syn_scales[k],
                    )
                )
            self.et_bottom.append(
                EligibilityTrace2D(
                    batch_size, n_curr, n_lower, cfg,
                    decay_r=decay_rs[k], decay_d=decay_ds[k], syn_scale=syn_scales[k],
                ) if alloc_bot else None
            )
            self.et_top_self.append(
                EligibilityTrace2D(
                    batch_size, n_lower, n_curr, cfg,
                    decay_r=decay_rs[k - 1], decay_d=decay_ds[k - 1], syn_scale=syn_scales[k - 1],
                ) if (alloc_indirect_top and k >= 1) else None
            )
            self.et_top_upper.append(
                EligibilityTrace2D(
                    batch_size, n_curr, n_curr, cfg,
                    decay_r=decay_rs[k], decay_d=decay_ds[k], syn_scale=syn_scales[k],
                ) if alloc_indirect_top else None
            )
            self.e_prev.append(torch.zeros(batch_size, n_lower, device=cfg.device, dtype=cfg.dtype))

    @torch.no_grad()
    def forward_batch(
        self,
        features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        train: bool = True,
        return_spikes: bool = False,
        return_z_bar_bar: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        dataset.py の DataLoader 出力形式:
            features: (batch_size, num_frames, n_in)
            mask:     (batch_size, num_frames)  [1.0: 有効, 0.0: パディング]
        を受け取り、cfg.input_scale を適用した上で各フレームを frame_repeat_steps 連続提示し、
        順伝播・オンライン学習を実行する。
        - 第1層 (k=0) の予測誤差: e^{(0), t} = x^t - W^{top, (0)} z_bar_bar^{(1), t - delta}
          (delta = cfg.pred_horizon_steps; pred_horizon_frames=0 で従来の delta=1 と同一)
        - 第2層以降 (k>=1) の予測誤差: e^{(k), t} = z_bar_bar^{(k), t} - W^{top, (k)} z_bar_bar^{(k+1), t}
          (同時刻 t の階層的予測符号化。学習シグナルも現在時刻 t のトレースへ直接適用)
        - 因果的 Masked Predictive Coding (train=True かつ cfg.use_causal_mask=True のとき):
          * precision モード: マスクされた感覚入力チャネルのボトムアップ誤差を0遮断し (e_in = e_loss * keep_mask)、
            内部再帰・トップダウン動態で補完しつつ、クリーンな x^t に対する予測誤差 e_loss で学習する。
          * zero_input モード: ボトムアップ入力 x_in = x * keep_mask とし、学習ターゲットはクリーンな x^t を用いる。
        - cfg.direct_w_top=True のとき、W^{top} は直接予測誤差勾配 (-e^{(k)} z_bar_bar^T) のみで更新。
        - 更新間隔は cfg.update_interval_steps に従う (None ならバッチ末尾で1回更新)。
        """
        cfg = self.cfg
        L = self.n_layers
        repeat_steps = cfg.frame_repeat_steps
        update_steps = cfg.update_interval_steps
        delta = cfg.pred_horizon_steps  # >= 1
        train_w_bottom = train and (not cfg.freeze_w_bottom)
        use_indirect_w_top = train and (not cfg.direct_w_top)
        apply_causal_mask = train and cfg.use_causal_mask

        # 入力スケーリング (非破壊的に適用)
        if cfg.input_scale != 1.0:
            features = features * cfg.input_scale

        batch_size, num_frames, n_in = features.shape
        x_seq = features.repeat_interleave(repeat_steps, dim=1)
        seq_len = x_seq.shape[1]

        if mask is not None:
            m_seq = mask.repeat_interleave(repeat_steps, dim=1)
        else:
            m_seq = torch.ones((batch_size, seq_len), device=x_seq.device, dtype=x_seq.dtype)

        if apply_causal_mask:
            keep_frame = self._sample_causal_keep_mask(
                batch_size, num_frames, n_in, mask, x_seq.device, x_seq.dtype
            )
            keep_seq: Optional[torch.Tensor] = keep_frame.repeat_interleave(repeat_steps, dim=1)
        else:
            keep_seq = None

        valid_steps_per_sample = m_seq.sum(dim=1, keepdim=True).clamp(min=1.0)
        valid_steps = m_seq.sum().clamp(min=1.0).item()

        self.reset_state(batch_size, allocate_traces=train)

        grad_acc = {
            name: torch.zeros_like(p)
            for name, p in self.named_parameters()
            if p.requires_grad
        } if train else {}

        total_loss_e = [0.0 for _ in range(L)]
        total_loss_reg = 0.0
        reg_window_count = 0

        spike_counts = [
            torch.zeros((batch_size, self.layer_sizes[k]), device=x_seq.device, dtype=x_seq.dtype)
            for k in range(L)
        ]
        win_spikes = [
            torch.zeros((batch_size, self.layer_sizes[k]), device=x_seq.device, dtype=x_seq.dtype)
            for k in range(L)
        ]
        win_valid_steps = torch.zeros((batch_size, 1), device=x_seq.device, dtype=x_seq.dtype)

        spikes_out: Optional[List[torch.Tensor]] = (
            [
                torch.empty((batch_size, seq_len, self.layer_sizes[k]), device=x_seq.device, dtype=x_seq.dtype)
                for k in range(L)
            ]
            if return_spikes
            else None
        )
        z_bar_bar_out: Optional[List[torch.Tensor]] = (
            [
                torch.empty((batch_size, seq_len, self.layer_sizes[k]), device=x_seq.device, dtype=x_seq.dtype)
                for k in range(L)
            ]
            if return_z_bar_bar
            else None
        )

        # 第1層の因果的先読み予測 (delta ステップ前参照) 用リングバッファ
        z_hist_len = delta + 2
        z_bar_bar_l1_hist = torch.zeros(
            (z_hist_len, batch_size, self.layer_sizes[0]),
            device=x_seq.device,
            dtype=x_seq.dtype,
        )
        zeros_l1 = torch.zeros((batch_size, self.layer_sizes[0]), device=x_seq.device, dtype=x_seq.dtype)

        # 第1層の学習時のみ、delta ステップ前の二重フィルタ済み適格性トレース e_bar_bar を保持
        et_hist_len = delta + 1
        if train:
            et_rec0_hist = torch.zeros(
                (et_hist_len, batch_size, self.layer_sizes[0], self.layer_sizes[0]),
                device=x_seq.device,
                dtype=x_seq.dtype,
            )
            et_bot0_hist = (
                torch.zeros(
                    (et_hist_len, batch_size, self.layer_sizes[0], self.dims[0]),
                    device=x_seq.device,
                    dtype=x_seq.dtype,
                )
                if train_w_bottom
                else None
            )
            et_top_upper0_hist = (
                torch.zeros(
                    (et_hist_len, batch_size, self.layer_sizes[0], self.layer_sizes[0]),
                    device=x_seq.device,
                    dtype=x_seq.dtype,
                )
                if use_indirect_w_top
                else None
            )
            et_top_self1_hist = (
                torch.zeros(
                    (et_hist_len, batch_size, self.layer_sizes[0], self.layer_sizes[1]),
                    device=x_seq.device,
                    dtype=x_seq.dtype,
                )
                if (use_indirect_w_top and L > 1)
                else None
            )
        else:
            et_rec0_hist = None
            et_bot0_hist = None
            et_top_upper0_hist = None
            et_top_self1_hist = None

        w_rec_eff = [self.w_rec[k] * self.get_rec_mask(k) for k in range(L)]
        f_target = cfg.f_target_per_step

        for t in range(seq_len):
            x_t = x_seq[:, t, :]
            m_t = m_seq[:, t : t + 1]  # (B, 1)

            # 1. 全層の発火 z^t・疑似微分 psi^t・二重指数フィルタ済みスパイク z_bar_bar^t 計算
            z_curr: List[torch.Tensor] = []
            z_bar_bar_curr: List[torch.Tensor] = []
            for k in range(L):
                z_k, z_bar_bar_k = self.layers[k].compute_spike_and_surrogate()
                z_curr.append(z_k)
                z_bar_bar_curr.append(z_bar_bar_k)
                spike_counts[k].add_(z_k * m_t)
                win_spikes[k].add_(z_k * m_t)
                if spikes_out is not None:
                    spikes_out[k][:, t, :] = z_k
                if z_bar_bar_out is not None:
                    z_bar_bar_out[k][:, t, :] = z_bar_bar_k
            win_valid_steps.add_(m_t)

            # 第1層の z_bar_bar を履歴バッファへ記録し、delta / delta+1 ステップ前を取り出す
            z_bar_bar_l1_hist[t % z_hist_len].copy_(z_bar_bar_curr[0])
            z_l1_delayed = z_bar_bar_l1_hist[(t - delta) % z_hist_len] if t >= delta else zeros_l1
            z_l1_delayed_prev = z_bar_bar_l1_hist[(t - delta - 1) % z_hist_len] if t >= (delta + 1) else zeros_l1

            # 2. 各層のトップダウン予測誤差 e^{(k), t} (k = 0..L-1)
            #    - k == 0: クリーン x^t に対する予測誤差 e_curr[0] (学習ターゲット用) と、
            #              ボトムアップ駆動用の e_in_0 (マスク適用時は感覚遮断/0置換) を分離
            #    - k >= 1: 同時刻 t の階層的予測符号化 (z_bar_bar^{(k), t} - W^{top, (k)} z_bar_bar^{(k+1), t})
            e_curr: List[torch.Tensor] = []
            e_drive: List[torch.Tensor] = []
            for k in range(L):
                if k == 0:
                    pred_0 = torch.matmul(z_l1_delayed, self.w_top[0].t())
                    e_loss_0 = (x_t - pred_0) * m_t
                    if keep_seq is not None:
                        keep_t = keep_seq[:, t, :]
                        if cfg.mask_mode == "precision":
                            e_in_0 = e_loss_0 * keep_t
                        else:
                            e_in_0 = (x_t * keep_t - pred_0) * m_t
                    else:
                        e_in_0 = e_loss_0
                    e_curr.append(e_loss_0)
                    e_drive.append(e_in_0)
                    total_loss_e[0] += 0.5 * e_loss_0.pow(2).sum().item()
                else:
                    target_k = z_bar_bar_curr[k - 1]
                    pred_k = torch.matmul(z_bar_bar_curr[k], self.w_top[k].t())
                    e_k = (target_k - pred_k) * m_t
                    e_curr.append(e_k)
                    e_drive.append(e_k)
                    total_loss_e[k] += 0.5 * e_k.pow(2).sum().item()

            # 3. 適格性トレースの更新 & ウィンドウ内オンライン勾配蓄積
            if train:
                for k in range(L):
                    layer_k = self.layers[k]
                    self.et_rec[k].update(
                        layer_k.alpha, layer_k.rho, layer_k.beta,
                        layer_k.psi_prev, layer_k.psi, layer_k.b_prev, layer_k.z_prev,
                        layer_k.z_bar_bar_prev, mask_t=m_t,
                    )
                    if train_w_bottom:
                        et_bot_k = self.et_bottom[k]
                        assert et_bot_k is not None
                        et_bot_k.update(
                            layer_k.alpha, layer_k.rho, layer_k.beta,
                            layer_k.psi_prev, layer_k.psi, layer_k.b_prev, layer_k.z_prev,
                            self.e_prev[k], mask_t=m_t,
                        )
                    if use_indirect_w_top:
                        et_top_up_k = self.et_top_upper[k]
                        assert et_top_up_k is not None
                        # k==0: d e^{(0), t-1} / d W^{top, (0)} = -z_bar_bar^{(1), t - delta - 1}
                        # k>=1: d e^{(k), t-1} / d W^{top, (k)} = -z_bar_bar^{(k+1), t - 1}
                        top_upper_pre = z_l1_delayed_prev if k == 0 else layer_k.z_bar_bar_prev
                        et_top_up_k.update(
                            layer_k.alpha, layer_k.rho, layer_k.beta,
                            layer_k.psi_prev, layer_k.psi, layer_k.b_prev, layer_k.z_prev,
                            top_upper_pre, mask_t=m_t,
                        )
                        if k >= 1:
                            et_self_k = self.et_top_self[k]
                            assert et_self_k is not None
                            layer_lower = self.layers[k - 1]
                            et_self_k.update(
                                layer_lower.alpha, layer_lower.rho, layer_lower.beta,
                                layer_lower.psi_prev, layer_lower.psi, layer_lower.b_prev, layer_lower.z_prev,
                                layer_k.z_bar_bar_prev, mask_t=m_t,
                            )

                assert et_rec0_hist is not None
                et_rec0_hist[t % et_hist_len].copy_(self.et_rec[0].e_bar_bar)
                if train_w_bottom:
                    assert et_bot0_hist is not None and self.et_bottom[0] is not None
                    et_bot0_hist[t % et_hist_len].copy_(self.et_bottom[0].e_bar_bar)
                if use_indirect_w_top:
                    assert et_top_upper0_hist is not None and self.et_top_upper[0] is not None
                    et_top_upper0_hist[t % et_hist_len].copy_(self.et_top_upper[0].e_bar_bar)
                    if L > 1:
                        assert et_top_self1_hist is not None and self.et_top_self[1] is not None
                        et_top_self1_hist[t % et_hist_len].copy_(self.et_top_self[1].e_bar_bar)

                # --- 第1層 (k=0) の学習シグナル適用 ---
                # (a) 上位層誤差由来 e^{(1), t} -> 現在時刻 t の e_bar_bar へ適用
                if L > 1:
                    L_self_0 = e_curr[1]
                    grad_acc["w_rec.0"].add_(
                        torch.einsum("bi,bij->ij", L_self_0, self.et_rec[0].e_bar_bar)
                    )
                    if train_w_bottom:
                        assert self.et_bottom[0] is not None
                        grad_acc["w_bottom.0"].add_(
                            torch.einsum("bi,bij->ij", L_self_0, self.et_bottom[0].e_bar_bar)
                        )
                    if use_indirect_w_top:
                        assert self.et_top_upper[0] is not None and self.et_top_self[1] is not None
                        weighted_top_self0 = torch.einsum(
                            "bm,bmj->mj", L_self_0, self.et_top_upper[0].e_bar_bar
                        )
                        grad_acc["w_top.0"].sub_(torch.matmul(self.w_bottom[0].t(), weighted_top_self0))
                        grad_acc["w_top.1"].add_(
                            torch.einsum("bi,bij->ij", L_self_0, self.et_top_self[1].e_bar_bar)
                        )

                # (b) 入力層誤差フィードバック -B^{(0)} e^{(0), t} -> delta ステップ前の e_bar_bar へ適用
                if t >= delta:
                    L_fb_0 = -torch.matmul(e_curr[0], self.get_B(0).t())
                    idx_d = (t - delta) % et_hist_len
                    grad_acc["w_rec.0"].add_(
                        torch.einsum("bi,bij->ij", L_fb_0, et_rec0_hist[idx_d])
                    )
                    if train_w_bottom:
                        assert et_bot0_hist is not None
                        grad_acc["w_bottom.0"].add_(
                            torch.einsum("bi,bij->ij", L_fb_0, et_bot0_hist[idx_d])
                        )
                    if use_indirect_w_top:
                        assert et_top_upper0_hist is not None
                        weighted_top_fb0 = torch.einsum(
                            "bm,bmj->mj", L_fb_0, et_top_upper0_hist[idx_d]
                        )
                        grad_acc["w_top.0"].sub_(torch.matmul(self.w_bottom[0].t(), weighted_top_fb0))
                        if L > 1:
                            assert et_top_self1_hist is not None
                            grad_acc["w_top.1"].add_(
                                torch.einsum("bi,bij->ij", L_fb_0, et_top_self1_hist[idx_d])
                            )

                # --- 第2層以降 (k >= 1) の学習シグナル適用 (同時刻 t で完結) ---
                if L > 1:
                    L_curr: List[Optional[torch.Tensor]] = [None] * L
                    for k in range(1, L):
                        fb = torch.matmul(e_curr[k], self.get_B(k).t())
                        if k < L - 1:
                            L_curr[k] = e_curr[k + 1] - fb
                        else:
                            L_curr[k] = -fb

                    for k in range(1, L):
                        L_k = L_curr[k]
                        assert L_k is not None
                        grad_acc[f"w_rec.{k}"].add_(
                            torch.einsum("bi,bij->ij", L_k, self.et_rec[k].e_bar_bar)
                        )
                        if train_w_bottom:
                            et_bot_k = self.et_bottom[k]
                            assert et_bot_k is not None
                            grad_acc[f"w_bottom.{k}"].add_(
                                torch.einsum("bi,bij->ij", L_k, et_bot_k.e_bar_bar)
                            )
                        if use_indirect_w_top:
                            et_top_up_k = self.et_top_upper[k]
                            assert et_top_up_k is not None
                            weighted_top_upper = torch.einsum(
                                "bm,bmj->mj", L_k, et_top_up_k.e_bar_bar
                            )
                            grad_acc[f"w_top.{k}"].sub_(torch.matmul(self.w_bottom[k].t(), weighted_top_upper))

                            # k == 1 の et_top_self[1] は第1層の (a)/(b) ブロックで delta 整合適用済み
                            if k >= 2:
                                et_self_k = self.et_top_self[k]
                                assert et_self_k is not None
                                L_lower = L_curr[k - 1]
                                assert L_lower is not None
                                grad_acc[f"w_top.{k}"].add_(
                                    torch.einsum("bi,bij->ij", L_lower, et_self_k.e_bar_bar)
                                )

                # --- w_top の直接勾配項 (-e^{(k), t} z_bar_bar^T) ---
                grad_acc["w_top.0"].sub_(torch.einsum("bi,bj->ij", e_curr[0], z_l1_delayed))
                for k in range(1, L):
                    grad_acc[f"w_top.{k}"].sub_(
                        torch.einsum("bi,bj->ij", e_curr[k], z_bar_bar_curr[k])
                    )

            # 4 & 5. 入力電流の計算と次時刻 t+1 への膜電位・不応期・適応閾値の更新
            #        ボトムアップ駆動には e_drive[k] を用いる (k=0 はマスク適用済み誤差)
            for k in range(L):
                I_rec_k = torch.matmul(z_bar_bar_curr[k], w_rec_eff[k].t())
                I_bottom_k = torch.matmul(e_drive[k], self.w_bottom[k].t())
                e_self_k = e_curr[k + 1] if k < L - 1 else None
                self.layers[k].update_membrane_and_adaptation(
                    e_self=e_self_k, I_bottom=I_bottom_k, I_rec=I_rec_k
                )

            self.e_prev = e_drive

            # 6. 指定間隔ごと (または最終ステップ) に発火率正則化の計算 & パラメータ更新
            is_update_step = (
                (update_steps is not None and (t + 1) % update_steps == 0)
                or (t == seq_len - 1)
            )
            if is_update_step:
                win_active = (win_valid_steps > 0).to(x_seq.dtype)  # (B, 1)
                num_active = win_active.sum().item()

                if num_active > 0:
                    win_denom = win_valid_steps.clamp(min=1.0)
                    f_av_win = [win_spikes[k] / win_denom for k in range(L)]

                    loss_reg_win = 0.0
                    for k in range(L):
                        reg_k = 0.5 * (f_av_win[k] - f_target).pow(2).sum(dim=-1, keepdim=True)
                        loss_reg_win += (reg_k * win_active).sum().item() / num_active
                    total_loss_reg += loss_reg_win
                    reg_window_count += 1

                    if train:
                        if cfg.c_reg > 0.0:
                            L_reg = [
                                (cfg.c_reg * (f_av_win[k] - f_target) / win_denom) * win_active
                                for k in range(L)
                            ]
                            for k in range(L):
                                grad_acc[f"w_rec.{k}"].add_(
                                    torch.einsum("bi,bij->ij", L_reg[k], self.et_rec[k].e_sum)
                                )
                                if train_w_bottom:
                                    et_bot_k = self.et_bottom[k]
                                    assert et_bot_k is not None
                                    grad_acc[f"w_bottom.{k}"].add_(
                                        torch.einsum("bi,bij->ij", L_reg[k], et_bot_k.e_sum)
                                    )
                                if use_indirect_w_top:
                                    et_top_up_k = self.et_top_upper[k]
                                    assert et_top_up_k is not None
                                    weighted_reg_top = torch.einsum(
                                        "bm,bmj->mj", L_reg[k], et_top_up_k.e_sum
                                    )
                                    grad_acc[f"w_top.{k}"].sub_(torch.matmul(self.w_bottom[k].t(), weighted_reg_top))

                                    if k >= 1:
                                        et_self_k = self.et_top_self[k]
                                        assert et_self_k is not None
                                        grad_acc[f"w_top.{k}"].add_(
                                            torch.einsum("bi,bij->ij", L_reg[k - 1], et_self_k.e_sum)
                                        )

                        self.optimizer.zero_grad()
                        for name, p in self.named_parameters():
                            if not p.requires_grad:
                                continue
                            g = grad_acc[name] / num_active
                            if name.startswith("w_rec."):
                                layer_idx = int(name.split(".")[1])
                                g = g * self.get_rec_mask(layer_idx)
                            p.grad = g

                        if cfg.grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_(
                                [p for p in self.parameters() if p.requires_grad],
                                cfg.grad_clip,
                            )

                        self.optimizer.step()

                        for k in range(L):
                            mask_k = self.get_rec_mask(k)
                            self.w_rec[k].mul_(mask_k)
                            w_rec_eff[k] = self.w_rec[k] * mask_k

                if train:
                    for g_buf in grad_acc.values():
                        g_buf.zero_()
                    for k in range(L):
                        self.et_rec[k].e_sum.zero_()
                        if train_w_bottom:
                            et_bot_k = self.et_bottom[k]
                            assert et_bot_k is not None
                            et_bot_k.e_sum.zero_()
                        if use_indirect_w_top:
                            et_top_up_k = self.et_top_upper[k]
                            assert et_top_up_k is not None
                            et_top_up_k.e_sum.zero_()
                            et_self_k = self.et_top_self[k]
                            if et_self_k is not None:
                                et_self_k.e_sum.zero_()

                for k in range(L):
                    win_spikes[k].zero_()
                win_valid_steps.zero_()

        result: Dict[str, torch.Tensor] = {
            "loss_reg": torch.tensor(total_loss_reg / max(1, reg_window_count)),
        }
        for k in range(L):
            result[f"loss_e{k}"] = torch.tensor(total_loss_e[k] / valid_steps)
            f_av_k = spike_counts[k] / valid_steps_per_sample
            result[f"fr_l{k + 1}_hz"] = torch.tensor(f_av_k.mean().item() * (1000.0 / cfg.dt))
            if spikes_out is not None:
                result[f"spikes_l{k + 1}"] = spikes_out[k]
            if z_bar_bar_out is not None:
                result[f"z_bar_bar_l{k + 1}"] = z_bar_bar_out[k]

        return result
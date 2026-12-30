#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage-2 Frozen CTC Readout Evaluation (39-Phoneme PER [%]) on TIMIT for BiCycleHCPNetwork.
Uses the exact same evaluation protocol as `eval_gru_cpc_timit_ctc.py`
(audio-only inference with active top-down feedback cycles, frozen features,
Linear / MLP512 CTC readout, Greedy & Prefix Beam Search decoding).

Usage:
    python3 Code/comparison_basemodel/src/eval_bicycle_hcp_timit_ctc.py \
        --checkpoint Code/comparison_basemodel/runs/bicycle_hcp_3L512_timit_20ep/best_model.pt \
        --timit_dir Code/HP_E-prop/data/processed/timit_v1 \
        --hpeprop_dir Code/HP_E-prop \
        --layer all \
        --readout linear \
        --out_json Code/comparison_basemodel/runs/bicycle_hcp_3L512_timit_20ep/ctc_eval_all_linear.json \
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from train_bicycle_hcp import BiCycleHCPConfig, BiCycleHCPNetwork  # type: ignore
from train_supervised_eprop_ctc import (  # type: ignore
    compute_edit_stats_39,
    ctc_beam_search_decode,
    split_ctc_targets,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CachedFeatDataset(Dataset):
    def __init__(self, feats: List[torch.Tensor], targets: List[torch.Tensor]) -> None:
        self.feats = feats
        self.targets = targets

    def __len__(self) -> int:
        return len(self.feats)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.feats[idx], self.targets[idx]


def collate_cached(batch: List[Tuple[torch.Tensor, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    feats = [b[0] for b in batch]
    tgts = [b[1] for b in batch]
    in_lens = torch.tensor([f.size(0) for f in feats], dtype=torch.long)
    tgt_lens = torch.tensor([t.size(0) for t in tgts], dtype=torch.long)
    padded_f = nn.utils.rnn.pad_sequence(feats, batch_first=True, padding_value=0.0)
    concat_t = torch.cat(tgts, dim=0)
    return {
        "features": padded_f,
        "input_lengths": in_lens,
        "ctc_targets": concat_t,
        "target_lengths": tgt_lens,
    }


@torch.no_grad()
def extract_split_features(
    model: BiCycleHCPNetwork,
    loader: DataLoader,
    layer_spec: str,
    device: torch.device,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], Dict[str, float]]:
    model.eval()
    feats_out: List[torch.Tensor] = []
    tgts_out: List[torch.Tensor] = []
    fr_sums = [0.0 for _ in range(model.n_layers)]
    n_batches = 0

    for batch in loader:
        x = batch["features"].to(device, non_blocking=True)
        m = batch["mask"].to(device, non_blocking=True)
        in_lens = batch["input_lengths"].tolist()
        tgt_list = split_ctc_targets(batch["ctc_targets"], batch["target_lengths"])

        dyn = model.forward_dynamics(
            audio_features=x,
            phoneme_onehot=None,
            mask_f=m,
            save_for_eprop=False,
        )
        layer_outs: List[torch.Tensor] = dyn["h_100"]  # type: ignore
        fr_b: List[float] = dyn["fr_hz"]               # type: ignore
        for k in range(model.n_layers):
            fr_sums[k] += fr_b[k]
        n_batches += 1

        if layer_spec == "all":
            h = torch.cat(layer_outs, dim=-1)
        else:
            l_idx = int(layer_spec) - 1
            h = layer_outs[l_idx]

        h_cpu = h.cpu()
        for i, L_i in enumerate(in_lens):
            feats_out.append(h_cpu[i, : int(L_i)].clone())
            tgts_out.append(torch.tensor(tgt_list[i], dtype=torch.long))

    fr_avg = {f"fr_l{k + 1}_hz": fr_sums[k] / max(1, n_batches) for k in range(model.n_layers)}
    return feats_out, tgts_out, fr_avg


class CTCReadout(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        readout: str = "linear",
        mlp_hidden: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if readout == "linear":
            self.net = nn.Sequential(
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                nn.Linear(in_dim, out_dim),
            )
        elif readout == "mlp":
            self.net = nn.Sequential(
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                nn.Linear(in_dim, mlp_hidden),
                nn.LayerNorm(mlp_hidden),
                nn.GELU(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                nn.Linear(mlp_hidden, out_dim),
            )
        else:
            raise ValueError(f"Unsupported readout: {readout}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def evaluate_readout(
    readout: nn.Module,
    loader: DataLoader,
    blank_id: int,
    phn61_to_39: np.ndarray,
    device: torch.device,
    beam_width: int = 1,
) -> Tuple[float, float]:
    readout.eval()
    loss_sum = 0.0
    tok_sum = 0
    edits_sum = 0
    refs_sum = 0

    for batch in loader:
        x = batch["features"].to(device, non_blocking=True)
        in_lens = batch["input_lengths"].to(device, non_blocking=True)
        tgts = batch["ctc_targets"].to(device, non_blocking=True)
        tgt_lens = batch["target_lengths"].to(device, non_blocking=True)

        logits = readout(x)
        log_probs = F.log_softmax(logits.transpose(0, 1), dim=-1)
        loss_s = F.ctc_loss(
            log_probs, tgts, in_lens, tgt_lens,
            blank=blank_id, reduction="sum", zero_infinity=True,
        )
        loss_sum += float(loss_s.item())
        tok_sum += int(tgt_lens.sum().item())

        hyps = ctc_beam_search_decode(log_probs, in_lens, blank_id=blank_id, beam_width=beam_width)
        refs = split_ctc_targets(batch["ctc_targets"], batch["target_lengths"])
        ed, rf = compute_edit_stats_39(hyps, refs, phn61_to_39)
        edits_sum += ed
        refs_sum += rf

    return loss_sum / max(1, tok_sum), 100.0 * edits_sum / max(1, refs_sum)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate frozen BiCycle-HCP on TIMIT CTC 39-phoneme PER.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--timit_dir", type=str, required=True)
    parser.add_argument("--hpeprop_dir", type=str, required=True)
    parser.add_argument("--layer", type=str, default="all", help="'all' or 1-based layer index ('1', '2', '3')")
    parser.add_argument("--readout", type=str, default="linear", choices=["linear", "mlp"])
    parser.add_argument("--mlp_hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--extract_batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--beam_width", type=int, default=10)
    parser.add_argument("--untrained", action="store_true", help="Evaluate randomly initialized untrained model")
    parser.add_argument("--out_json", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    src_cpc = os.path.join(os.path.abspath(args.hpeprop_dir), "src_cpc")
    if src_cpc not in sys.path:
        sys.path.insert(0, src_cpc)
    from dataset import TimitDataset, load_phoneme_mappings, timit_collate_fn  # type: ignore

    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    phn_meta = load_phoneme_mappings(args.timit_dir)
    blank_id = int(phn_meta["blank_id_61"])
    n_out = int(phn_meta["num_classes_61"]) + 1
    phn61_to_39 = np.asarray(phn_meta["phn61_to_39"], dtype=np.int64)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = BiCycleHCPConfig.from_dict(ckpt["config"])
    model = BiCycleHCPNetwork(cfg).to(device)
    if not args.untrained:
        model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tag = "Untrained BiCycle-HCP" if args.untrained else "Trained BiCycle-HCP"
    print(f"Extracting frozen {tag} features (layer={args.layer}, audio-only w/ feedback) on TIMIT train/dev/test...")
    t0 = time.time()
    loaders_raw = {
        sp: DataLoader(
            TimitDataset(args.timit_dir, split=sp, feature_type="fbank", use_reduced_ctc_targets=False),
            batch_size=args.extract_batch_size,
            shuffle=False,
            collate_fn=timit_collate_fn,
            num_workers=2,
        )
        for sp in ("train", "develop", "test")
    }
    tr_f, tr_t, tr_fr = extract_split_features(model, loaders_raw["train"], args.layer, device)
    dv_f, dv_t, dv_fr = extract_split_features(model, loaders_raw["develop"], args.layer, device)
    te_f, te_t, te_fr = extract_split_features(model, loaders_raw["test"], args.layer, device)
    in_dim = int(tr_f[0].size(1))
    print(f"  Extracted dim={in_dim} in {time.time() - t0:.1f}s | Test FR={te_fr}")

    gen = torch.Generator().manual_seed(args.seed)
    tr_loader = DataLoader(
        CachedFeatDataset(tr_f, tr_t),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_cached,
        generator=gen,
    )
    dv_loader = DataLoader(
        CachedFeatDataset(dv_f, dv_t),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_cached,
    )
    te_loader = DataLoader(
        CachedFeatDataset(te_f, te_t),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_cached,
    )

    readout = CTCReadout(
        in_dim, n_out, readout=args.readout, mlp_hidden=args.mlp_hidden, dropout=args.dropout
    ).to(device)
    opt = torch.optim.AdamW(readout.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_dev_per = float("inf")
    best_state = None
    best_ep = 0

    for ep in range(1, args.epochs + 1):
        readout.train()
        for batch in tr_loader:
            x = batch["features"].to(device, non_blocking=True)
            in_lens = batch["input_lengths"].to(device, non_blocking=True)
            tgts = batch["ctc_targets"].to(device, non_blocking=True)
            tgt_lens = batch["target_lengths"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            log_probs = F.log_softmax(readout(x).transpose(0, 1), dim=-1)
            loss = F.ctc_loss(
                log_probs, tgts, in_lens, tgt_lens,
                blank=blank_id, reduction="mean", zero_infinity=True,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(readout.parameters(), 1.0)
            opt.step()
        sched.step()

        dv_loss, dv_per = evaluate_readout(readout, dv_loader, blank_id, phn61_to_39, device, beam_width=1)
        if dv_per < best_dev_per:
            best_dev_per = dv_per
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in readout.state_dict().items()}

        if ep % 10 == 0 or ep == 1 or ep == args.epochs:
            print(
                f"  Ep {ep:02d}/{args.epochs:02d} | Dev CTC: {dv_loss:.3f} "
                f"| Dev PER39 (Greedy): {dv_per:.2f}% (best={best_dev_per:.2f}%)"
            )

    assert best_state is not None
    readout.load_state_dict(best_state)
    dv_l_g, dv_p_g = evaluate_readout(readout, dv_loader, blank_id, phn61_to_39, device, beam_width=1)
    te_l_g, te_p_g = evaluate_readout(readout, te_loader, blank_id, phn61_to_39, device, beam_width=1)
    _, dv_p_b = evaluate_readout(readout, dv_loader, blank_id, phn61_to_39, device, beam_width=args.beam_width)
    _, te_p_b = evaluate_readout(readout, te_loader, blank_id, phn61_to_39, device, beam_width=args.beam_width)

    print(f"\n=== {tag} TIMIT CTC Result (layer={args.layer}, readout={args.readout}, best_ep={best_ep}) ===")
    print(f"  [Greedy] Develop PER(39)  : {dv_p_g:.2f}% (CTC={dv_l_g:.3f})")
    print(f"  [Greedy] Core Test PER(39): {te_p_g:.2f}% (CTC={te_l_g:.3f})")
    print(f"  [Beam{args.beam_width:02d}] Develop PER(39)  : {dv_p_b:.2f}%")
    print(f"  [Beam{args.beam_width:02d}] Core Test PER(39): {te_p_b:.2f}%")

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "checkpoint": os.path.abspath(args.checkpoint),
                    "untrained": args.untrained,
                    "layer": args.layer,
                    "readout": args.readout,
                    "best_epoch": best_ep,
                    "dev_greedy_per39": dv_p_g,
                    "test_greedy_per39": te_p_g,
                    "dev_beam_per39": dv_p_b,
                    "test_beam_per39": te_p_b,
                    "beam_width": args.beam_width,
                    "train_fr_hz": tr_fr,
                    "dev_fr_hz": dv_fr,
                    "test_fr_hz": te_fr,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )


if __name__ == "__main__":
    main()
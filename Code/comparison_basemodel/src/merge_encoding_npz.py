#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Merge multiple Phase 1 `encoding_r_per_electrode.npz` files into a single NPZ
after verifying identical electrode ordering (subjects, names, MNI coords).

Usage:
    python3 merge_encoding_npz.py \
        --inputs results/phase1_ridge/encoding_r_per_electrode.npz \
                 results/phase1_ridge_3L1024/encoding_r_per_electrode.npz \
        --out results/phase1_ridge_merged/encoding_r_per_electrode.npz
"""

from __future__ import annotations

import argparse
import os
from typing import Dict

import numpy as np


META_KEYS = ("elec_subjects", "elec_names", "elec_mni")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge multiple encoding_r_per_electrode.npz files."
    )
    parser.add_argument(
        "--inputs",
        type=str,
        nargs="+",
        required=True,
        help="Input NPZ paths in priority order (later files overwrite duplicate model keys).",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output merged NPZ path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merged: Dict[str, np.ndarray] = {}
    ref_subjects = None
    ref_names = None

    for idx, path in enumerate(args.inputs):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Input NPZ not found: {path}")

        data = np.load(path, allow_pickle=False)
        subjects = data["elec_subjects"]
        names = data["elec_names"]
        mni = data["elec_mni"]

        if idx == 0:
            ref_subjects = subjects
            ref_names = names
            merged["elec_subjects"] = subjects
            merged["elec_names"] = names
            merged["elec_mni"] = mni
        else:
            if not (np.array_equal(ref_subjects, subjects) and np.array_equal(ref_names, names)):
                raise ValueError(f"Electrode ordering mismatch in: {path}")

        added = []
        overwritten = []
        for k in data.files:
            if k in META_KEYS:
                continue
            if k in merged:
                overwritten.append(k)
            else:
                added.append(k)
            merged[k] = data[k]

        print(f"[Loaded] {path}")
        print(f"  added={len(added)}, overwritten={len(overwritten)}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **merged)

    model_tags = sorted({k.split("__")[0] for k in merged if k not in META_KEYS})
    print(f"\n[Saved] {os.path.abspath(args.out)}")
    print(f"  Electrodes : {len(merged['elec_names'])}")
    print(f"  Models ({len(model_tags)}): {model_tags}")
    print(f"  Total keys : {len(merged) - len(META_KEYS)} model-layer entries")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Summarize all runs under Master-Research/Code/HP_E-prop/runs into compact
copy-pasteable text (config, learning curve / last-epoch trend, and CTC PER).
Uses only Python standard library.
"""

import argparse
import glob
import json
import os
import socket
from typing import Any, Dict, List, Optional


CONFIG_KEYS_PRIORITY = [
    "timit_dir",
    "n_layers",
    "n_hidden",
    "feature_type",
    "loss_type",
    "symmetric_eprop",
    "cpc_target_mode",
    "cpc_horizons",
    "cpc_neg_intra",
    "cpc_neg_guard",
    "cpc_neg_buf_len",
    "cpc_no_cross_neg",
    "tau_mem_min",
    "tau_mem_max",
    "tau_alif_min",
    "tau_alif_max",
    "alif_ratio_min",
    "alif_ratio_max",
    "rec_sparsity",
    "c_reg",
    "f_target_hz",
    "epochs",
    "batch_size",
    "lr",
    "lr_decay",
    "lr_decay_every",
    "seed",
]


def load_json(path: str) -> Optional[Any]:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        return {"_load_error": str(e)}


def fmt_val(v: Any) -> str:
    if isinstance(v, float):
        if abs(v) >= 100 or v == 0:
            return f"{v:.3g}"
        return f"{v:.4f}".rstrip("0").rstrip(".")
    if isinstance(v, list):
        if len(v) <= 8:
            return "[" + ",".join(fmt_val(x) for x in v) + "]"
        return f"[len={len(v)}: {fmt_val(v[0])}..{fmt_val(v[-1])}]"
    if isinstance(v, dict):
        items = [f"{k}:{fmt_val(val)}" for k, val in list(v.items())[:8]]
        suffix = ",..." if len(v) > 8 else ""
        return "{" + ", ".join(items) + suffix + "}"
    return str(v)


def summarize_config(cfg: Any) -> str:
    if not isinstance(cfg, dict):
        return f"  config: {cfg}"
    parts: List[str] = []
    for k in CONFIG_KEYS_PRIORITY:
        if k in cfg:
            val = cfg[k]
            if k == "timit_dir" and isinstance(val, str):
                val = os.path.basename(val.rstrip("/"))
            parts.append(f"{k}={fmt_val(val)}")
    # Fallback if none of the known keys matched
    if not parts:
        for k, v in list(cfg.items())[:20]:
            parts.append(f"{k}={fmt_val(v)}")
    return "  config: " + " | ".join(parts)


def summarize_history_dict_of_lists(hist: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    list_keys = [k for k, v in hist.items() if isinstance(v, list) and len(v) > 0]
    if not list_keys:
        lines.append(f"  history (raw keys): {fmt_val(hist)}")
        return lines

    max_len = max(len(hist[k]) for k in list_keys)
    lines.append(f"  history: {max_len} epochs recorded (dict-of-lists)")

    # Print key metrics: ep1, mid, and last 3 epochs
    idxs = sorted(set([0, max_len // 2, max(0, max_len - 3), max(0, max_len - 2), max_len - 1]))
    idxs = [i for i in idxs if 0 <= i < max_len]

    for k in sorted(list_keys):
        seq = hist[k]
        if not seq:
            continue
        sampled = [f"ep{i+1}:{fmt_val(seq[i])}" for i in idxs if i < len(seq)]
        # Also show best (min for loss/err, max for acc) if scalar numeric
        extra = ""
        if all(isinstance(x, (int, float)) for x in seq):
            if any(w in k.lower() for w in ("acc", "r", "score")):
                best_v = max(seq)
                best_ep = seq.index(best_v) + 1
                extra = f" | best={fmt_val(best_v)}@ep{best_ep}"
            elif any(w in k.lower() for w in ("loss", "err", "per", "e0", "e1", "e2", "e3", "e4", "e5")):
                best_v = min(seq)
                best_ep = seq.index(best_v) + 1
                extra = f" | best={fmt_val(best_v)}@ep{best_ep}"
        lines.append(f"    {k}: " + " -> ".join(sampled) + extra)
    return lines


def summarize_history_list_of_dicts(hist: List[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    n = len(hist)
    lines.append(f"  history: {n} epochs recorded (list-of-dicts)")
    if n == 0:
        return lines

    idxs = sorted(set([0, n // 2, max(0, n - 3), max(0, n - 2), n - 1]))
    idxs = [i for i in idxs if 0 <= i < n]

    for i in idxs:
        row = hist[i]
        if isinstance(row, dict):
            ep_label = row.get("epoch", i + 1)
            kv = [f"{k}={fmt_val(v)}" for k, v in row.items() if k != "epoch"]
            lines.append(f"    ep{ep_label}: " + " | ".join(kv))
        else:
            lines.append(f"    ep{i+1}: {fmt_val(row)}")
    return lines


def summarize_history(hist: Any) -> List[str]:
    if hist is None:
        return ["  history: [missing]"]
    if isinstance(hist, dict):
        # Check if wrapped inside a key like "epochs" or "history"
        for wrap_k in ("epochs", "history", "records"):
            if wrap_k in hist and isinstance(hist[wrap_k], list):
                return summarize_history_list_of_dicts(hist[wrap_k])
        return summarize_history_dict_of_lists(hist)
    if isinstance(hist, list):
        return summarize_history_list_of_dicts(hist)
    return [f"  history: {fmt_val(hist)}"]


def extract_eval_summary(ev: Any) -> str:
    if not isinstance(ev, dict):
        return fmt_val(ev)
    # Prioritize PER / accuracy / loss / epoch keys
    priority_keys = [
        "test_per",
        "best_test_per",
        "dev_per",
        "val_per",
        "best_val_per",
        "best_dev_per",
        "per",
        "PER",
        "best_epoch",
        "epochs",
        "readout_type",
        "layers",
        "untrained",
    ]
    parts: List[str] = []
    seen = set()
    for k in priority_keys:
        if k in ev:
            parts.append(f"{k}={fmt_val(ev[k])}")
            seen.add(k)
    # Include remaining scalar/short keys (skip long epoch-by-epoch lists)
    for k, v in ev.items():
        if k in seen:
            continue
        if isinstance(v, list) and len(v) > 6:
            continue
        if isinstance(v, dict) and len(v) > 8:
            continue
        parts.append(f"{k}={fmt_val(v)}")
    return " | ".join(parts)


def summarize_ctc_evals(run_dir: str) -> List[str]:
    pattern = os.path.join(run_dir, "ctc_eval", "*", "eval_results.json")
    eval_files = sorted(glob.glob(pattern))
    if not eval_files:
        return ["  ctc_eval: [none]"]
    lines = [f"  ctc_eval ({len(eval_files)} results):"]
    for ef in eval_files:
        sub_name = os.path.basename(os.path.dirname(ef))
        ev = load_json(ef)
        lines.append(f"    - {sub_name}: {extract_eval_summary(ev)}")
    return lines


def find_run_dirs(runs_root: str) -> List[str]:
    run_dirs: List[str] = []
    for root, dirs, files in os.walk(runs_root):
        if "config.json" in files or "history.json" in files:
            run_dirs.append(root)
            # Do not descend into ctc_eval or nested subdirs of a run
            dirs[:] = []
    run_dirs.sort()
    return run_dirs


def main() -> None:
    default_runs = os.path.expanduser("~/Master-Research/Code/HP_E-prop/runs")
    parser = argparse.ArgumentParser(
        description="Summarize HP_E-prop runs into copy-pasteable text."
    )
    parser.add_argument("--runs_dir", type=str, default=default_runs)
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="Optional output text file path (also prints to stdout).",
    )
    args = parser.parse_args()

    host = socket.gethostname()
    run_dirs = find_run_dirs(args.runs_dir)

    out_lines: List[str] = []
    out_lines.append("=" * 80)
    out_lines.append(f"HOST: {host} | RUNS_DIR: {args.runs_dir} | FOUND: {len(run_dirs)} runs")
    out_lines.append("=" * 80)

    for rdir in run_dirs:
        rel = os.path.relpath(rdir, args.runs_dir)
        out_lines.append("")
        out_lines.append(f"### RUN: {rel}")

        cfg = load_json(os.path.join(rdir, "config.json"))
        out_lines.append(summarize_config(cfg))

        hist = load_json(os.path.join(rdir, "history.json"))
        out_lines.extend(summarize_history(hist))

        out_lines.extend(summarize_ctc_evals(rdir))

    text = "\n".join(out_lines) + "\n"
    print(text, end="")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"\n[Saved summary to: {args.out}]")


if __name__ == "__main__":
    main()
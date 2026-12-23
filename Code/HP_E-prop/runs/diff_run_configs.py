#!/usr/bin/env python3
"""
Compare config.json across key successful (12/16) and collapsed (12/19+) runs
and write the diff (plus optional git log of src_cpc) to a text file.
Uses only Python standard library.
"""

import argparse
import json
import os
import socket
import subprocess
from typing import Any, Dict, List, Tuple


CANDIDATE_RUNS: List[Tuple[str, str]] = [
    (
        "1216_3L512_TIMIT_OK",
        "hcp_eprop_3L512_cpc_intra_h468_6912_81216_10ep_20261216_174859",
    ),
    (
        "1217_3L1024_TIMIT_OK",
        "hcp_eprop_3L1024_cpc_intra_h468_6912_81216_10ep_20261217_234844",
    ),
    (
        "1219_6L512_TIMIT_NG",
        "hcp_eprop_6L512_cpc_intra_h468_to_202836_15ep_20261219_001856_20261219_001857",
    ),
    (
        "1219_6L512_TIMIT_RESUMED_NG",
        "hcp_eprop_6L512_cpc_intra_h468_to_202836_15ep_resumed_20261219_195502",
    ),
    (
        "1219_6L512_Libri_NG",
        "hcp_eprop_6L512_libri_10h_tuned_cpc_intra_10ep_20261219_234513_20261219_234513",
    ),
    (
        "1221_3L512_Libri_NG",
        "hcp_eprop_3L512_libri_10h_cpc_intra_10ep_20261221_114349_20261221_114349",
    ),
]


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_git_log(repo_dir: str) -> str:
    try:
        res = subprocess.run(
            [
                "git",
                "-C",
                repo_dir,
                "log",
                "--since=2026-12-16",
                "--stat",
                "--",
                "Code/HP_E-prop/src_cpc",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
        if res.returncode == 0:
            return "(no commits in Code/HP_E-prop/src_cpc since 2026-12-16)"
        return f"(git log failed: {res.stderr.strip()})"
    except Exception as e:
        return f"(git log skipped: {e})"


def main() -> None:
    host = socket.gethostname()
    default_repo = os.path.expanduser("~/Master-Research")
    default_runs = os.path.join(default_repo, "Code/HP_E-prop/runs")
    default_out = os.path.expanduser(f"~/config_diff_{host}.txt")

    parser = argparse.ArgumentParser(
        description="Write config.json diffs between 12/16 OK runs and 12/19+ NG runs to a file."
    )
    parser.add_argument("--runs_dir", type=str, default=default_runs)
    parser.add_argument("--repo_dir", type=str, default=default_repo)
    parser.add_argument("--out", type=str, default=default_out)
    args = parser.parse_args()

    found_cfgs: Dict[str, Dict[str, Any]] = {}
    found_paths: Dict[str, str] = {}

    for label, dirname in CANDIDATE_RUNS:
        cfg_path = os.path.join(args.runs_dir, dirname, "config.json")
        if os.path.isfile(cfg_path):
            found_cfgs[label] = load_json(cfg_path)
            found_paths[label] = cfg_path

    lines: List[str] = []
    lines.append("=" * 80)
    lines.append(f"HOST     : {host}")
    lines.append(f"RUNS_DIR : {args.runs_dir}")
    lines.append(f"FOUND    : {len(found_cfgs)} / {len(CANDIDATE_RUNS)} candidate runs")
    lines.append("=" * 80)
    for label, path in found_paths.items():
        lines.append(f"  [{label}] {path}")

    if len(found_cfgs) < 2:
        lines.append("\n[WARN] Fewer than 2 candidate configs found on this host.")
    else:
        labels = list(found_cfgs.keys())
        all_keys = sorted(set().union(*[c.keys() for c in found_cfgs.values()]))

        lines.append("\n=== DIFF ONLY (keys differing across found runs) ===")
        diff_count = 0
        for k in all_keys:
            vals = [found_cfgs[lb].get(k, "<MISSING>") for lb in labels]
            if len({json.dumps(v, sort_keys=True) for v in vals}) > 1:
                diff_count += 1
                lines.append(f"\n{k}:")
                for lb, v in zip(labels, vals):
                    lines.append(f"  {lb:<28}: {v}")
        lines.append(f"\n[Total differing keys: {diff_count} / {len(all_keys)}]")

    lines.append("\n" + "=" * 80)
    lines.append("=== GIT LOG (Code/HP_E-prop/src_cpc since 2026-12-16) ===")
    lines.append("=" * 80)
    lines.append(get_git_log(args.repo_dir))

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[Saved] {out_path} ({len(lines)} lines, {len(found_cfgs)} runs compared)")


if __name__ == "__main__":
    main()
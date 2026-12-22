#!/usr/bin/env python3
"""
Wrapper to run src/eval_ctc_z_bar_bar.py with src_cpc/model.py taking precedence.
"""

import importlib.util
import os
import sys


def main() -> None:
    cpc_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.abspath(os.path.join(cpc_dir, "..", "src"))

    # Put src_cpc first so `from model import ...` resolves to src_cpc/model.py
    sys.path.insert(0, src_dir)
    sys.path.insert(0, cpc_dir)

    target_script = os.path.join(src_dir, "eval_ctc_z_bar_bar.py")
    spec = importlib.util.spec_from_file_location("eval_ctc_z_bar_bar", target_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {target_script}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""Explicit new-run entry point for the DetaNet-aligned common UV experiment.

No training is started by importing this script. Resume always writes a NEW
directory. --max-updates denotes the TOTAL successful-update count, including
updates already present in the source checkpoint; bounded runs never test.
"""
from __future__ import annotations

import argparse
import json

from spect_vae.dual_jepa.detanet_aligned_training import load_config, run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", default="jepa", choices=("jepa",))
    parser.add_argument("--output", required=True, help="NEW output directory, never an existing run")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--initialize", help="Explicit JEPA checkpoint; fresh JEPA only")
    parser.add_argument("--initialize-sha256", help="Required expected source JEPA SHA256")
    parser.add_argument("--resume", help="Exact complete aligned-training checkpoint")
    parser.add_argument("--resume-sha256", help="Required expected resume SHA256")
    parser.add_argument("--max-updates", type=int, default=0,
        help="Bounded verification only: TOTAL successful updates including resumed updates; 0=full budget")
    parser.add_argument("--limit-per-split", type=int, default=0, help="Bounded deterministic data view; 0=all")
    parser.add_argument("--stop-file", action="append", default=[], help="Additional cooperative STOP marker")
    args = parser.parse_args()
    result = run_training(load_config(args.config), config_path=args.config,
        method=args.method, output=args.output, device=args.device,
        initialize=args.initialize, initialize_sha256=args.initialize_sha256,
        resume=args.resume, resume_sha256=args.resume_sha256,
        max_updates=args.max_updates, limit_per_split=args.limit_per_split,
        stop_files=args.stop_file)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

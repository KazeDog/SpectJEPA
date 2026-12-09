#!/usr/bin/env python3
"""Continue a verified H-NMR checkpoint using shared read-only lossless Zstandard frames."""
import argparse
import json
import os
from pathlib import Path

import yaml

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from spect_vae.dual_jepa.forward_spectra_zstd_training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--task", choices=("h_nmr",), required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--zstd-cache-root", required=True)
    parser.add_argument("--resume", required=True)
    parser.add_argument("--resume-sha256", required=True)
    parser.add_argument("--stop-after", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--control-root")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    summary = train(config, args.task, args.method, args.output,
                    cache_root=args.zstd_cache_root, resume=args.resume,
                    resume_sha256=args.resume_sha256, stop_after=args.stop_after,
                    train_limit=args.train_limit, val_limit=args.val_limit,
                    device=args.device, control_root=args.control_root)
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()


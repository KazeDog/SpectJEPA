#!/usr/bin/env python3
"""Fine-tune one structure-to-spectrum task in a new independent directory."""
import argparse
import json
import os
from pathlib import Path
import yaml

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from spect_vae.dual_jepa.forward_spectra_training import train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--resume")
    p.add_argument("--stop-after", type=int, default=0)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--control-root")
    args = p.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    print(json.dumps(train(config, args.task, args.method, args.output, resume=args.resume,
        stop_after=args.stop_after, train_limit=args.train_limit, val_limit=args.val_limit,
        device=args.device, control_root=args.control_root), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

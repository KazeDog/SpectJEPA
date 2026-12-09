#!/usr/bin/env python
"""Full-library CLS retrieval. Query encodes only requested spectra; candidate only graph."""
import argparse
import itertools
import json
from pathlib import Path

import torch

from spect_vae.dual_jepa.data import sha256
from spect_vae.dual_jepa.training import load_model
from spect_vae.dual_jepa.evaluation import evaluate
from spect_vae.dual_jepa.extensions import STRUCTURES





def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--query-index", required=True)
    parser.add_argument("--candidate-index")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--modalities", default="all", help="Comma-separated spectra, or all spectral combinations")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--row-group-cache", type=int, default=3, help="Raw parquet column cache capacity; changes I/O only")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    model, checkpoint = load_model(args.checkpoint, args.device)
    model.eval()
    names = [n for n in model.names if n not in STRUCTURES]
    combinations = ([list(c) for length in range(1, len(names) + 1) for c in itertools.combinations(names, length)]
                    if args.modalities == "all" else [args.modalities.split(",")])
    if any(n not in names for group in combinations for n in group):
        raise ValueError("Queries must specify supported spectral modalities only")
    with torch.no_grad():
        results = [evaluate(model, args.query_index, args.candidate_index or args.query_index,
                            args.split, c, args.batch_size, args.device, row_group_cache=args.row_group_cache) for c in combinations]
    report = {"checkpoint_sha256": sha256(args.checkpoint), "checkpoint_updates": int(model.updates),
              "retrieval_head_trained": checkpoint["config"]["training"].get("retrieval_weight", 0) > 0,
              "query_index_sha256": sha256(Path(args.query_index) / "provenance.json"),
              "candidate_index_sha256": sha256(Path(args.candidate_index or args.query_index) / "provenance.json"),
              "split": args.split, "results": results, "row_group_cache": args.row_group_cache}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
